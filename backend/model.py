"""SDC-1 two-plant, plant-level 15-minute AC_POWER forecasting.

CSV files supplied with the project have each entire record wrapped in an extra
pair of quotes. read_solar_csv() handles that format without modifying originals.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")

EXPECTED_COLUMNS = [
    "DATE_TIME", "PLANT_ID", "SOURCE_KEY", "DC_POWER", "AC_POWER",
    "DAILY_YIELD", "TOTAL_YIELD", "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE", "IRRADIATION"
]
NUMERIC_COLUMNS = [
    "PLANT_ID", "DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD",
    "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"
]
AGGREGATE_COLUMNS = [
    "AC_POWER", "DC_POWER", "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE", "IRRADIATION", "INVERTER_COUNT"
]
LAG_COLUMNS = [
    "AC_POWER", "DC_POWER", "IRRADIATION",
    "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"
]
LAGS = (1, 2, 4, 96)
INTERVAL_MINUTES = 15
HORIZON_MINUTES = 15
HISTORY_LENGTH = 97
SUPPORTED_PLANT_IDS = (4135001, 4136001)


def read_solar_csv(path: str | Path) -> pd.DataFrame:
    """Read the uploaded CSV format, including the extra outer quote per row."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    records = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.rstrip("\r\n")
            if line.startswith('"') and line.endswith('"'):
                line = line[1:-1]
            parsed = next(csv.reader([line]))
            records.append(parsed)

    if not records:
        raise ValueError(f"Dataset is empty: {path}")
    header = [str(c).replace("\ufeff", "").strip() for c in records[0]]
    if header != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in {path.name}.\n"
            f"Expected: {EXPECTED_COLUMNS}\nFound: {header}"
        )

    bad_rows = [i + 2 for i, row in enumerate(records[1:]) if len(row) != len(header)]
    if bad_rows:
        raise ValueError(f"Malformed CSV records in {path.name}, lines: {bad_rows[:10]}")

    frame = pd.DataFrame(records[1:], columns=header)
    frame["DATE_TIME"] = pd.to_datetime(frame["DATE_TIME"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["DATE_TIME", "PLANT_ID", "AC_POWER", "DC_POWER"])
    frame["PLANT_ID"] = frame["PLANT_ID"].astype(int)
    return frame.reset_index(drop=True)


def aggregate_to_plant(inverter_frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate inverter rows to one plant row per timestamp."""
    result = (
        inverter_frame.groupby(["DATE_TIME", "PLANT_ID"], as_index=False)
        .agg(
            AC_POWER=("AC_POWER", "sum"),
            DC_POWER=("DC_POWER", "sum"),
            AMBIENT_TEMPERATURE=("AMBIENT_TEMPERATURE", "mean"),
            MODULE_TEMPERATURE=("MODULE_TEMPERATURE", "mean"),
            IRRADIATION=("IRRADIATION", "mean"),
            INVERTER_COUNT=("SOURCE_KEY", "nunique"),
        )
        .sort_values(["PLANT_ID", "DATE_TIME"])
        .reset_index(drop=True)
    )
    return result


def load_both_plants(plant1_path: str | Path, plant2_path: str | Path) -> pd.DataFrame:
    p1 = read_solar_csv(plant1_path)
    p2 = read_solar_csv(plant2_path)
    expected = {4135001, 4136001}
    actual = set(p1["PLANT_ID"].unique()) | set(p2["PLANT_ID"].unique())
    if not expected.issubset(actual):
        raise ValueError(f"Expected plant IDs {sorted(expected)}, found {sorted(actual)}")
    combined = pd.concat([p1, p2], ignore_index=True)
    return aggregate_to_plant(combined)


def _add_features_for_plant(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("DATE_TIME").set_index("DATE_TIME")
    grid = pd.date_range(group.index.min(), group.index.max(), freq="15min")
    group = group.reindex(grid)
    group.index.name = "DATE_TIME"

    # Preserve plant identity through missing timestamps.
    plant_id = int(group["PLANT_ID"].dropna().iloc[0])
    group["PLANT_ID"] = plant_id
    group["INVERTER_COUNT"] = group["INVERTER_COUNT"].fillna(0)

    group["hour"] = group.index.hour
    group["dayofweek"] = group.index.dayofweek
    group["dayofyear"] = group.index.dayofyear
    group["hour_sin"] = np.sin(2 * np.pi * group["hour"] / 24)
    group["hour_cos"] = np.cos(2 * np.pi * group["hour"] / 24)
    group["doy_sin"] = np.sin(2 * np.pi * group["dayofyear"] / 365.25)
    group["doy_cos"] = np.cos(2 * np.pi * group["dayofyear"] / 365.25)

    for column in LAG_COLUMNS:
        for lag in LAGS:
            group[f"{column}_lag_{lag}"] = group[column].shift(lag)

    group["target"] = group["AC_POWER"].shift(-1)
    group["target_time"] = pd.Series(group.index, index=group.index).shift(-1)
    group = group.reset_index()

    # 96 previous intervals are required for the 24-hour lag used by the model.
    group = group.iloc[96:].copy()
    return group


def build_supervised_dataset(plant_level: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    pieces = [
        _add_features_for_plant(group.copy())
        for _, group in plant_level.groupby("PLANT_ID")
    ]
    data = pd.concat(pieces, ignore_index=True)
    data = data.dropna(subset=["target", "target_time"]).copy()

    # PLANT_ID remains in the dataset for grouping, plant-wise evaluation,
    # reporting and API routing, but is intentionally excluded from model inputs.
    feature_columns = [
        "AC_POWER", "DC_POWER", "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE", "IRRADIATION", "INVERTER_COUNT",
        "hour", "dayofweek", "dayofyear", "hour_sin", "hour_cos",
        "doy_sin", "doy_cos",
    ]
    for column in LAG_COLUMNS:
        for lag in LAGS:
            feature_columns.append(f"{column}_lag_{lag}")

    data = data.sort_values(["DATE_TIME", "PLANT_ID"]).reset_index(drop=True)
    return data, feature_columns


def chronological_split(data: pd.DataFrame):
    """Shared timestamp boundaries and a 15-minute purge between partitions."""
    unique_times = np.array(sorted(data["DATE_TIME"].unique()))
    if len(unique_times) < 300:
        raise ValueError("Not enough distinct timestamps for a reliable time-based split.")

    train_boundary = pd.Timestamp(unique_times[int(len(unique_times) * 0.70)])
    test_boundary = pd.Timestamp(unique_times[int(len(unique_times) * 0.85)])
    purge = pd.Timedelta(minutes=HORIZON_MINUTES)

    train = data[data["DATE_TIME"] < train_boundary - purge].copy()
    validation = data[
        (data["DATE_TIME"] >= train_boundary)
        & (data["DATE_TIME"] < test_boundary - purge)
    ].copy()
    test = data[data["DATE_TIME"] >= test_boundary].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("A chronological split is empty; inspect dataset coverage.")
    return train, validation, test


def _metric_row(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denominator = np.abs(y_true) + np.abs(y_pred)
    smape = np.mean(
        np.divide(
            2 * np.abs(y_pred - y_true),
            denominator,
            out=np.zeros_like(denominator, dtype=float),
            where=denominator != 0,
        )
    ) * 100
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "sMAPE_percent": float(smape),
    }


def _build_candidate_models() -> dict:
    """Return estimators. Imputation is applied once, outside the estimators."""
    candidates = {
        "Polynomial Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
            ("regressor", Ridge(alpha=10.0)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=18, min_samples_leaf=2,
            min_samples_split=4, max_features=0.8,
            n_jobs=-1, random_state=42,
        ),
    }

    try:
        from xgboost import XGBRegressor
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=500, learning_rate=0.04, max_depth=6,
            min_child_weight=3, subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.05, reg_lambda=2.0,
            objective="reg:squarederror", eval_metric="rmse",
            n_jobs=-1, random_state=42,
        )
    except Exception as exc:
        print(f"Skipping XGBoost (import unavailable): {exc}")

    try:
        from catboost import CatBoostRegressor
        candidates["CatBoost"] = CatBoostRegressor(
            iterations=500, learning_rate=0.04, depth=7,
            l2_leaf_reg=5, loss_function="RMSE",
            verbose=False, allow_writing_files=False, random_seed=42,
        )
    except Exception as exc:
        print(f"Skipping CatBoost (import unavailable): {exc}")

    try:
        from lightgbm import LGBMRegressor
        candidates["LightGBM"] = LGBMRegressor(
            n_estimators=500, learning_rate=0.04, num_leaves=31,
            min_child_samples=30, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=2.0, verbosity=-1, random_state=42, n_jobs=-1,
        )
    except Exception as exc:
        print(f"Skipping LightGBM (import unavailable): {exc}")

    return candidates




def _iqr_bounds(values: pd.Series) -> tuple[float, float]:
    """Return Tukey IQR bounds from a reference (training) series."""
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return (float("-inf"), float("inf"))
    q1, q3 = clean.quantile([0.25, 0.75])
    spread = q3 - q1
    return float(q1 - 1.5 * spread), float(q3 + 1.5 * spread)


def build_deviation_analysis(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    imputer,
    selected_model,
    output_dir: Path,
) -> dict:
    """Calibrate per-plant deviation thresholds on validation, then analyse held-out test."""
    X_val = pd.DataFrame(
        imputer.transform(validation[feature_columns]),
        columns=feature_columns, index=validation.index
    )
    X_test = pd.DataFrame(
        imputer.transform(test[feature_columns]),
        columns=feature_columns, index=test.index
    )
    val = validation[["DATE_TIME", "target_time", "PLANT_ID", "IRRADIATION",
                      "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]].copy()
    val["actual"] = validation["target"].to_numpy()
    val["predicted"] = selected_model.predict(X_val)
    val["absolute_deviation"] = (val["actual"] - val["predicted"]).abs()

    # A separate threshold for each plant accounts for different error scales.
    thresholds = (
        val.groupby("PLANT_ID")["absolute_deviation"]
        .quantile(0.95).to_dict()
    )

    report = test[["DATE_TIME", "target_time", "PLANT_ID", "IRRADIATION",
                   "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]].copy()
    report["actual_generation"] = test["target"].to_numpy()
    report["predicted_generation"] = selected_model.predict(X_test)
    report["deviation"] = report["actual_generation"] - report["predicted_generation"]
    report["absolute_deviation"] = report["deviation"].abs()
    report["threshold"] = report["PLANT_ID"].map(thresholds)
    report["is_unusual_deviation"] = report["absolute_deviation"] > report["threshold"]

    # Sensor/environment outlier screening uses TRAIN-only bounds, not test data.
    sensor_columns = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
    bounds = {}
    for plant_id, group in train.groupby("PLANT_ID"):
        bounds[int(plant_id)] = {}
        for col in sensor_columns:
            bounds[int(plant_id)][col] = _iqr_bounds(group[col])
    for col in sensor_columns:
        lows = report["PLANT_ID"].map({pid: vals[col][0] for pid, vals in bounds.items()})
        highs = report["PLANT_ID"].map({pid: vals[col][1] for pid, vals in bounds.items()})
        report[f"{col.lower()}_outside_train_iqr"] = (
            (report[col] < lows) | (report[col] > highs)
        ).fillna(False)

    outlier_cols = [f"{c.lower()}_outside_train_iqr" for c in sensor_columns]
    report["any_environmental_outlier"] = report[outlier_cols].any(axis=1)
    report["review_status"] = np.where(
        report["is_unusual_deviation"], "Needs investigation", "Within expected error range"
    )
    report["interpretation_note"] = np.where(
        report["is_unusual_deviation"],
        "Large prediction difference; investigate context before drawing conclusions.",
        "No unusually large prediction difference under the validation threshold."
    )

    # Summaries describe associations, not causal explanations.
    report["hour"] = pd.to_datetime(report["target_time"]).dt.hour
    report["irradiation_band"] = pd.cut(
        report["IRRADIATION"], bins=[-np.inf, 0.05, 0.2, 0.5, np.inf],
        labels=["Very low", "Low", "Medium", "High"]
    ).astype("object").fillna("Unknown")

    hourly = report.groupby(["PLANT_ID", "hour"], dropna=False).agg(
        readings=("is_unusual_deviation", "size"),
        unusual_deviations=("is_unusual_deviation", "sum"),
        mean_absolute_deviation=("absolute_deviation", "mean")
    ).reset_index()
    irradiation = report.groupby(["PLANT_ID", "irradiation_band"], dropna=False).agg(
        readings=("is_unusual_deviation", "size"),
        unusual_deviations=("is_unusual_deviation", "sum"),
        mean_absolute_deviation=("absolute_deviation", "mean")
    ).reset_index()
    sensor_association = report.groupby(
        ["PLANT_ID", "any_environmental_outlier"], dropna=False
    ).agg(
        readings=("is_unusual_deviation", "size"),
        unusual_deviations=("is_unusual_deviation", "sum"),
        mean_absolute_deviation=("absolute_deviation", "mean")
    ).reset_index()

    report.to_csv(output_dir / "deviation_analysis_test.csv", index=False)
    hourly.to_csv(output_dir / "deviations_by_hour.csv", index=False)
    irradiation.to_csv(output_dir / "deviations_by_irradiation_band.csv", index=False)
    sensor_association.to_csv(output_dir / "deviations_vs_environmental_outliers.csv", index=False)

    summary = {
        "threshold_method": "95th percentile of absolute validation residuals, calculated separately per plant",
        "thresholds_by_plant": {str(int(k)): float(v) for k, v in thresholds.items()},
        "test_rows": int(len(report)),
        "unusual_deviation_count": int(report["is_unusual_deviation"].sum()),
        "unusual_deviation_rate_percent": float(report["is_unusual_deviation"].mean() * 100),
        "environmental_outlier_count": int(report["any_environmental_outlier"].sum()),
        "caution": "Deviation and IQR flags are screening signals only. They do not prove equipment faults or sensor failure. Weather fields not present in the dataset cannot be evaluated."
    }
    (output_dir / "deviation_analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def train_and_save(
    plant1_path: str | Path,
    plant2_path: str | Path,
    output_dir: str | Path = ".",
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inverter_data = pd.concat(
        [read_solar_csv(plant1_path), read_solar_csv(plant2_path)],
        ignore_index=True,
    )
    plant_level = aggregate_to_plant(inverter_data)
    supervised, feature_columns = build_supervised_dataset(plant_level)
    train, validation, test = chronological_split(supervised)

    X_train, y_train = train[feature_columns], train["target"]
    X_val, y_val = validation[feature_columns], validation["target"]
    X_test, y_test = test[feature_columns], test["target"]

    candidates = _build_candidate_models()
    rows = []
    fitted = {}
    imputer = SimpleImputer(strategy="median")
    X_train_i = pd.DataFrame(
        imputer.fit_transform(X_train), columns=feature_columns, index=X_train.index
    )
    X_val_i = pd.DataFrame(
        imputer.transform(X_val), columns=feature_columns, index=X_val.index
    )
    X_test_i = pd.DataFrame(
        imputer.transform(X_test), columns=feature_columns, index=X_test.index
    )

    for name, estimator in candidates.items():
        start = time.time()
        estimator.fit(X_train_i, y_train)
        fit_seconds = time.time() - start
        val_prediction = estimator.predict(X_val_i)
        test_prediction = estimator.predict(X_test_i)

        val_metrics = _metric_row(y_val, val_prediction)
        test_metrics = _metric_row(y_test, test_prediction)
        rows.append({
            "Model": name,
            **{f"Validation_{k}": v for k, v in val_metrics.items()},
            **{f"Test_{k}": v for k, v in test_metrics.items()},
            "Fit_seconds": fit_seconds,
        })
        fitted[name] = estimator
        print(
            f"{name}: validation RMSE={val_metrics['RMSE']:.3f}, "
            f"test RMSE={test_metrics['RMSE']:.3f}"
        )

    comparison = pd.DataFrame(rows).sort_values("Validation_RMSE").reset_index(drop=True)
    winner_name = str(comparison.iloc[0]["Model"])
    winner_test_model = fitted[winner_name]
    test_prediction = winner_test_model.predict(X_test_i)

    plant_metrics = []
    test_detail = test[["DATE_TIME", "PLANT_ID", "target"]].copy()
    test_detail["prediction"] = test_prediction
    for plant_id, group in test_detail.groupby("PLANT_ID"):
        plant_metrics.append({
            "PLANT_ID": int(plant_id),
            "Rows": int(len(group)),
            **_metric_row(group["target"], group["prediction"]),
        })

    # Refit the chosen model on train + validation after final test evaluation.
    train_validation = pd.concat([train, validation], ignore_index=True)
    final_imputer = SimpleImputer(strategy="median")
    X_trainval_i = pd.DataFrame(
        final_imputer.fit_transform(train_validation[feature_columns]),
        columns=feature_columns,
    )
    production_model = _build_candidate_models()[winner_name]
    production_model.fit(X_trainval_i, train_validation["target"])

    artifact = {
        "model": production_model,
        "imputer": final_imputer,
        "model_name": winner_name,
        "feature_columns": feature_columns,
        "plant_ids": list(SUPPORTED_PLANT_IDS),
        "target": "AC_POWER",
        "prediction_level": "plant",
        "forecast_horizon_minutes": HORIZON_MINUTES,
        "interval_minutes": INTERVAL_MINUTES,
        "history_length": HISTORY_LENGTH,
        "trained_on": "Plant_1_Merged.csv + Plant_2_Merged.csv",
        "validation_winner": winner_name,
    }

    joblib.dump(artifact, output_dir / "model.pkl")

    metadata = {
        "artifact": "model.pkl",
        "model": winner_name,
        "target": "plant-level AC_POWER",
        "forecast_horizon_minutes": HORIZON_MINUTES,
        "history_length": HISTORY_LENGTH,
        "feature_set_version": "solariq_15min_v3_without_plant_id_feature",
        "input_feature_count": len(feature_columns),
        "input_features": feature_columns,
        "plant_id_in_model_inputs": False,
        "plant_id_retained_for": [
            "plant grouping", "plant-wise evaluation", "API plant selection",
            "anomaly reports"
        ],
        "training_split": "chronological 70/15/15 with 15-minute boundary purge",
        "selection_rule": "lowest validation RMSE",
        "trained_from": [Path(plant1_path).name, Path(plant2_path).name],
        "note": "PLANT_ID is retained as dataset metadata and excluded from model input features."
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    pd.DataFrame(plant_metrics).to_csv(output_dir / "test_metrics_by_plant.csv", index=False)
    test_detail["target_time"] = test["target_time"].to_numpy()
    test_detail.to_csv(output_dir / "test_predictions.csv", index=False)

    deviation_summary = build_deviation_analysis(
        train, validation, test, feature_columns, imputer,
        winner_test_model, output_dir
    )

    if hasattr(production_model, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": feature_columns,
            "importance": production_model.feature_importances_,
        }).sort_values("importance", ascending=False)
        importance.to_csv(output_dir / "feature_importance.csv", index=False)

    summary = {
        "plant_id_in_model_inputs": False,
        "plant_id_retained_in_dataset_and_reports": True,
        "input_feature_count": len(feature_columns),
        "input_features": feature_columns,
        "deviation_analysis": deviation_summary,
        "winner": winner_name,
        "comparison": comparison.to_dict(orient="records"),
        "test_metrics_by_plant": plant_metrics,
        "rows": {
            "plant_level_total": int(len(plant_level)),
            "supervised_total": int(len(supervised)),
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
        },
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nSelected model: {winner_name}")
    print(f"Saved artifact: {(output_dir / 'model.pkl').resolve()}")
    return summary


def build_latest_feature(history: Iterable[dict], feature_columns: list[str]) -> pd.DataFrame:
    """Convert the latest 97 plant-level readings into the model's feature row."""
    records = list(history)
    if len(records) != HISTORY_LENGTH:
        raise ValueError(
            f"Exactly {HISTORY_LENGTH} readings are required "
            f"(24 hours of history plus the current reading); received {len(records)}."
        )

    frame = pd.DataFrame(records)
    required = [
        "timestamp", "plant_id", "ac_power", "dc_power",
        "ambient_temperature", "module_temperature", "irradiation",
        "inverter_count",
    ]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing history fields: {missing}")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    if frame["timestamp"].isna().any():
        raise ValueError("Every history timestamp must be a valid ISO date/time.")
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError("History must be ordered oldest first and latest last.")

    plant_ids = frame["plant_id"].dropna().astype(int).unique()
    if len(plant_ids) != 1 or int(plant_ids[0]) not in SUPPORTED_PLANT_IDS:
        raise ValueError(f"All readings must belong to one supported plant: {SUPPORTED_PLANT_IDS}.")

    intervals = frame["timestamp"].diff().dropna()
    expected = pd.Timedelta(minutes=INTERVAL_MINUTES)
    if not (intervals == expected).all():
        raise ValueError("History timestamps must be consecutive 15-minute intervals.")

    latest = frame.iloc[-1]
    ts = latest["timestamp"]
    # plant_id is used to validate/label the request, not as a model feature.
    feature = {
        "AC_POWER": latest["ac_power"],
        "DC_POWER": latest["dc_power"],
        "AMBIENT_TEMPERATURE": latest["ambient_temperature"],
        "MODULE_TEMPERATURE": latest["module_temperature"],
        "IRRADIATION": latest["irradiation"],
        "INVERTER_COUNT": latest["inverter_count"],
        "hour": ts.hour,
        "dayofweek": ts.dayofweek,
        "dayofyear": ts.dayofyear,
        "hour_sin": np.sin(2 * np.pi * ts.hour / 24),
        "hour_cos": np.cos(2 * np.pi * ts.hour / 24),
        "doy_sin": np.sin(2 * np.pi * ts.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * ts.dayofyear / 365.25),
    }

    lag_positions = {1: -2, 2: -3, 4: -5, 96: -97}
    source_map = {
        "AC_POWER": "ac_power",
        "DC_POWER": "dc_power",
        "IRRADIATION": "irradiation",
        "AMBIENT_TEMPERATURE": "ambient_temperature",
        "MODULE_TEMPERATURE": "module_temperature",
    }
    for model_column, input_column in source_map.items():
        for lag, position in lag_positions.items():
            feature[f"{model_column}_lag_{lag}"] = frame.iloc[position][input_column]

    return pd.DataFrame([[feature.get(c, np.nan) for c in feature_columns]], columns=feature_columns)


def predict_from_history(history: Iterable[dict], artifact: dict) -> dict:
    feature_row = build_latest_feature(history, artifact["feature_columns"])
    transformed = artifact["imputer"].transform(feature_row)
    prediction = float(artifact["model"].predict(transformed)[0])
    records = list(history)
    latest_time = pd.Timestamp(records[-1]["timestamp"])
    return {
        "prediction_level": "plant",
        "plant_id": int(records[-1]["plant_id"]),
        "target": "AC_POWER",
        "forecast_horizon_minutes": 15,
        "input_timestamp": latest_time.isoformat(),
        "forecast_timestamp": (latest_time + pd.Timedelta(minutes=15)).isoformat(),
        "predicted_ac_power": prediction,
        "model": artifact["model_name"],
        "units": "dataset AC_POWER units",
    }


def load_artifact(path: str | Path = "model.pkl") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.resolve()} not found. Train first with: "
            "python model.py --train --plant1 Plant_1_Merged.csv --plant2 Plant_2_Merged.csv"
        )
    return joblib.load(path)


def main():
    parser = argparse.ArgumentParser(description="Train SDC-1 two-plant AC_POWER forecasting model.")
    parser.add_argument("--train", action="store_true", help="Train and compare all available models.")
    parser.add_argument("--plant1", default="Plant_1_Merged.csv")
    parser.add_argument("--plant2", default="Plant_2_Merged.csv")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    if args.train:
        train_and_save(args.plant1, args.plant2, args.output_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
