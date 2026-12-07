
from pathlib import Path
from typing import List
import json
import logging

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from backend.model import (
        HISTORY_LENGTH,
        SUPPORTED_PLANT_IDS,
        aggregate_to_plant,
        load_artifact,
        predict_from_history,
        read_solar_csv,
    )
except ModuleNotFoundError:
    from model import (
        HISTORY_LENGTH,
        SUPPORTED_PLANT_IDS,
        aggregate_to_plant,
        load_artifact,
        predict_from_history,
        read_solar_csv,
    )


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = BASE_DIR / "ml_models" / "model.pkl"
DATASET_DIR = PROJECT_DIR / "dataset"

METRICS_PATH = MODEL_PATH.parent / "test_metrics_by_plant.csv"
DEVIATIONS_PATH = MODEL_PATH.parent / "deviation_analysis_test.csv"

DEVIATION_SUMMARY_PATH = (
    MODEL_PATH.parent / "deviation_analysis_summary.json"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

artifact = load_artifact(MODEL_PATH)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="SolarIQ ML Prediction API",
    description=(
        "Database-free 15-minute plant-level "
        "AC_POWER forecasting API."
    ),
    version="1.1.0",
)


# ============================================================
# REQUEST MODELS
# ============================================================

class Reading(BaseModel):
    timestamp: str
    ac_power: float
    dc_power: float
    ambient_temperature: float
    module_temperature: float
    irradiation: float
    inverter_count: int = Field(ge=0)


class PredictionRequest(BaseModel):
    history: List[Reading]


# ============================================================
# COMMON FUNCTIONS
# ============================================================

def _validate_plant(plant_id: int):

    if plant_id not in SUPPORTED_PLANT_IDS:

        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported plant_id. "
                f"Supported IDs: {list(SUPPORTED_PLANT_IDS)}"
            ),
        )


def _run_prediction(history):

    try:

        return predict_from_history(
            history,
            artifact
        )

    except (ValueError, KeyError, TypeError) as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc


# ============================================================
# LOAD PLANT DATASET
# ============================================================

def _plant_dataset(plant_id: int) -> pd.DataFrame:

    """
    Load the correct historical dataset for the selected plant.
    Aggregate inverter readings into plant-level readings.
    """

    filename = (
        "Plant_1_Merged.csv"
        if plant_id == 4135001
        else "Plant_2_Merged.csv"
    )

    csv_path = DATASET_DIR / filename

    if not csv_path.exists():

        raise HTTPException(
            status_code=404,
            detail=f"Dataset not found: {filename}"
        )

    try:

        inverter_data = read_solar_csv(csv_path)

        plant_data = aggregate_to_plant(
            inverter_data
        )

        # Keep only the requested plant.
        plant_data = plant_data[
            plant_data["PLANT_ID"] == plant_id
        ].copy()

        plant_data["DATE_TIME"] = pd.to_datetime(
            plant_data["DATE_TIME"]
        )

        # Remove invalid and duplicate readings.
        plant_data = (
            plant_data
            .dropna(
                subset=[
                    "DATE_TIME",
                    "AC_POWER",
                    "DC_POWER"
                ]
            )
            .sort_values("DATE_TIME")
            .drop_duplicates(
                subset=["DATE_TIME"],
                keep="last"
            )
            .reset_index(drop=True)
        )

        if plant_data.empty:

            raise HTTPException(
                status_code=422,
                detail=f"No readings available for plant {plant_id}."
            )

        return plant_data

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Could not load {filename}: {str(exc)}"
        ) from exc


# ============================================================
# CONVERT DATASET ROWS INTO MODEL INPUT
# ============================================================

def _history_records(block: pd.DataFrame) -> list:

    records = []

    for row in block.itertuples(index=False):

        records.append({

            "timestamp": pd.Timestamp(
                row.DATE_TIME
            ).isoformat(),

            "ac_power": float(row.AC_POWER),

            "dc_power": float(row.DC_POWER),

            "ambient_temperature": float(
                row.AMBIENT_TEMPERATURE
            ),

            "module_temperature": float(
                row.MODULE_TEMPERATURE
            ),

            "irradiation": float(
                row.IRRADIATION
            ),

            "inverter_count": int(
                row.INVERTER_COUNT
            ),

        })

    return records


# ============================================================
# EXISTING LATEST CONTIGUOUS HISTORY
# ============================================================

def _latest_contiguous_history(plant_id: int):

    filename = (
        "Plant_1_Merged.csv"
        if plant_id == 4135001
        else "Plant_2_Merged.csv"
    )

    csv_path = DATASET_DIR / filename

    if not csv_path.exists():

        raise HTTPException(
            status_code=404,
            detail=f"Dataset not found: {filename}"
        )

    inverter_data = read_solar_csv(csv_path)

    plant_data = aggregate_to_plant(
        inverter_data
    )

    plant_data = plant_data[
        plant_data["PLANT_ID"] == plant_id
    ]

    plant_data = (
        plant_data
        .sort_values("DATE_TIME")
        .reset_index(drop=True)
    )

    timestamps = pd.to_datetime(
        plant_data["DATE_TIME"]
    )

    for end in range(
        len(plant_data),
        HISTORY_LENGTH - 1,
        -1
    ):

        start = end - HISTORY_LENGTH

        block = plant_data.iloc[
            start:end
        ].copy()

        differences = (
            timestamps.iloc[start + 1:end].reset_index(drop=True)
            -
            timestamps.iloc[start:end - 1].reset_index(drop=True)
        )

        if (
            len(block) == HISTORY_LENGTH
            and (
                differences == pd.Timedelta(minutes=15)
            ).all()
        ):

            return _history_records(block)

    raise HTTPException(
        status_code=422,
        detail=(
            f"No block of {HISTORY_LENGTH} consecutive "
            f"15-minute readings found for plant {plant_id}."
        ),
    )


# ============================================================
# FIND HISTORICAL READING FOR REQUESTED TIME
# ============================================================

def _time_matched_anchor(
    data: pd.DataFrame,
    requested_date: pd.Timestamp,
    target_time: str
):

    """
    Find a real historical reading before the requested time.

    First preference:
        Same month and day.

    Second preference:
        Same time of day from another historical date.

    The selected anchor must have 97 consecutive
    15-minute readings available before and including it.
    """

    try:

        hour, minute = map(
            int,
            target_time.split(":")
        )

        if not (
            0 <= hour <= 23
            and 0 <= minute <= 59
            and minute % 15 == 0
        ):
            raise ValueError

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Time must be a quarter-hour HH:MM value."
        )

    target_minutes = hour * 60 + minute

    dates = data["DATE_TIME"].dt.normalize()

    # --------------------------------------------------------
    # FIRST PREFERENCE: MATCH MONTH AND DAY
    # --------------------------------------------------------

    same_day = data[
        (
            data["DATE_TIME"].dt.month
            == requested_date.month
        )
        &
        (
            data["DATE_TIME"].dt.day
            == requested_date.day
        )
    ]["DATE_TIME"].dt.normalize().drop_duplicates().tolist()

    date_candidates = (
        same_day
        if same_day
        else dates.drop_duplicates().tolist()
    )

    for date_value in date_candidates:

        day_indices = data.index[
            (dates == date_value)
            &
            (
                (
                    data["DATE_TIME"].dt.hour * 60
                    + data["DATE_TIME"].dt.minute
                ) < target_minutes
            )
        ].tolist()

        day_indices.sort(
            key=lambda i: data.loc[i, "DATE_TIME"],
            reverse=True
        )

        for idx in day_indices:

            if idx < HISTORY_LENGTH - 1:
                continue

            block = data.iloc[
                idx - HISTORY_LENGTH + 1:idx + 1
            ]

            differences = (
                block["DATE_TIME"].diff().dropna()
            )

            if (
                differences == pd.Timedelta(minutes=15)
            ).all():

                method = (
                    "month_day_and_time"
                    if same_day
                    else "time_of_day_fallback"
                )

                return idx, method

    # --------------------------------------------------------
    # SECOND PREFERENCE: MATCH TIME OF DAY
    # --------------------------------------------------------

    candidates = []

    for idx, row in data.iterrows():

        minutes = (
            row["DATE_TIME"].hour * 60
            + row["DATE_TIME"].minute
        )

        if minutes >= target_minutes:
            continue

        if idx < HISTORY_LENGTH - 1:
            continue

        block = data.iloc[
            idx - HISTORY_LENGTH + 1:idx + 1
        ]

        differences = (
            block["DATE_TIME"].diff().dropna()
        )

        if not (
            differences == pd.Timedelta(minutes=15)
        ).all():
            continue

        candidates.append((

            target_minutes - minutes,

            -row["DATE_TIME"].value,

            idx

        ))

    if not candidates:

        raise HTTPException(
            status_code=422,
            detail=(
                f"No {HISTORY_LENGTH}-reading consecutive "
                f"history exists before {target_time}."
            )
        )

    candidates.sort()

    return (
        candidates[0][2],
        "time_of_day_fallback"
    )


# ============================================================
# RECURSIVE TIME-MATCHED FORECASTING
# ============================================================

def _forecast_to_time(
    plant_id: int,
    requested_date: str,
    target_time: str
):

    """
    Generate recursive AC_POWER predictions until the target time.

    Real historical readings are used as the initial anchor.

    Predicted AC_POWER is fed into the next prediction.

    Historical time-aligned environmental and DC_POWER
    values are used as proxies for future input features.
    They are not live sensor readings.
    """

    try:

        date_value = pd.Timestamp(
            requested_date
        ).normalize()

        hour, minute = map(
            int,
            target_time.split(":")
        )

        if not (
            0 <= hour <= 23
            and 0 <= minute <= 59
            and minute % 15 == 0
        ):
            raise ValueError

    except Exception:

        raise HTTPException(
            status_code=400,
            detail=(
                "Use date=YYYY-MM-DD and "
                "quarter-hour time=HH:MM."
            )
        )

    # Load the correct plant dataset.
    data = _plant_dataset(plant_id)

    # Find the historical anchor.
    anchor_idx, matching_method = _time_matched_anchor(
        data,
        date_value,
        target_time
    )

    # Select 97 consecutive real historical readings.
    history_frame = data.iloc[
        anchor_idx - HISTORY_LENGTH + 1:anchor_idx + 1
    ].copy()

    history = _history_records(
        history_frame
    )

    anchor_time = pd.Timestamp(
        history[-1]["timestamp"]
    )

    # Calculate the requested target timestamp.
    target_clock = (
        anchor_time.normalize()
        + pd.Timedelta(
            hours=hour,
            minutes=minute
        )
    )

    # Number of recursive 15-minute steps.
    steps = int(
        (
            target_clock - anchor_time
        ).total_seconds() // 900
    )

    if steps < 1:

        raise HTTPException(
            status_code=422,
            detail=(
                "No real anchor reading exists "
                "before the requested target."
            )
        )

    # Build timestamp lookup for historical sensor proxies.
    by_timestamp = {

        pd.Timestamp(row.DATE_TIME): row

        for row in data.itertuples(index=False)

    }

    predictions = []

    # --------------------------------------------------------
    # RECURSIVE PREDICTION LOOP
    # --------------------------------------------------------

    for step in range(1, steps + 1):

        next_time = (
            anchor_time
            + pd.Timedelta(minutes=15 * step)
        )

        # Predict next AC_POWER using the current 97 readings.
        result = _run_prediction(history)

        predicted_ac = float(
            result["predicted_ac_power"]
        )

        # Find historical values for future environmental inputs.
        proxy = by_timestamp.get(next_time)

        if proxy is None:

            same_clock = data[
                (
                    data["DATE_TIME"].dt.hour
                    == next_time.hour
                )
                &
                (
                    data["DATE_TIME"].dt.minute
                    == next_time.minute
                )
            ]

            if same_clock.empty:

                raise HTTPException(
                    status_code=422,
                    detail=(
                        "No historical sensor proxy exists for "
                        f"{next_time.strftime('%H:%M')}."
                    )
                )

            proxy = next(
                iter(
                    same_clock.itertuples(index=False)
                )
            )

        # Add predicted AC_POWER and historical proxy features.
        # The next iteration uses this updated history.

        history.append({

            "timestamp": next_time.isoformat(),

            "ac_power": predicted_ac,

            "dc_power": float(proxy.DC_POWER),

            "ambient_temperature": float(
                proxy.AMBIENT_TEMPERATURE
            ),

            "module_temperature": float(
                proxy.MODULE_TEMPERATURE
            ),

            "irradiation": float(
                proxy.IRRADIATION
            ),

            "inverter_count": int(
                proxy.INVERTER_COUNT
            ),

        })

        predictions.append(
            predicted_ac
        )

    # --------------------------------------------------------
    # FINAL FORECAST RESPONSE
    # --------------------------------------------------------

    return {

        "plant_id": plant_id,

        "prediction_level": "plant",

        "target": "AC_POWER",

        "forecast_horizon_minutes": 15,

        "target_date": requested_date,

        "target_time": target_time,

        "input_timestamp": anchor_time.isoformat(),

        "forecast_timestamp": target_clock.isoformat(),

        "predicted_ac_power": predictions[-1],

        "recursive_steps": steps,

        "model": artifact["model_name"],

        "units": "dataset AC_POWER units",

        "historical_reference_date": (
            anchor_time.date().isoformat()
        ),

        "matching_method": matching_method,

        "data_source": "time-matched historical dataset",

        "future_sensor_inputs": (
            "Historical time-aligned proxies; "
            "not live sensor measurements"
        ),

    }


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {

        "message": "SolarIQ ML API is running",

        "model": artifact["model_name"],

        "forecast_horizon_minutes": (
            artifact["forecast_horizon_minutes"]
        ),

        "docs": "/docs",

    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {

        "status": "healthy",

        "model_loaded": True

    }


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.get("/model-info")
def model_info():

    return {

        "model": artifact["model_name"],

        "target": artifact["target"],

        "prediction_level": artifact["prediction_level"],

        "forecast_horizon_minutes": (
            artifact["forecast_horizon_minutes"]
        ),

        "history_length": HISTORY_LENGTH,

        "input_feature_count": len(
            artifact["feature_columns"]
        ),

        "input_features": artifact["feature_columns"],

        "plant_id_used_as_model_feature": (
            "PLANT_ID" in artifact["feature_columns"]
        ),

        "supported_plants": list(
            SUPPORTED_PLANT_IDS
        ),

    }


# ============================================================
# MODEL METRICS
# ============================================================

@app.get("/metrics")
def metrics():

    if not METRICS_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="Test metrics file not found."
        )

    return pd.read_csv(
        METRICS_PATH
    ).to_dict(orient="records")


# ============================================================
# ANOMALY DETECTION
# ============================================================

@app.get("/anomalies")
def anomalies(
    plant_id: int | None = Query(default=None),
    unusual_only: bool = Query(default=True),
    limit: int = Query(default=200, ge=1, le=5000),
):

    if not DEVIATIONS_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="Deviation report not found."
        )

    try:

        frame = pd.read_csv(
            DEVIATIONS_PATH
        )

        required = [
            "PLANT_ID",
            "target_time",
            "is_unusual_deviation"
        ]

        missing = [
            col
            for col in required
            if col not in frame.columns
        ]

        if missing:

            raise HTTPException(
                status_code=500,
                detail=f"Missing report columns: {missing}"
            )

        frame["PLANT_ID"] = pd.to_numeric(
            frame["PLANT_ID"],
            errors="coerce"
        )

        if plant_id is not None:

            _validate_plant(plant_id)

            frame = frame[
                frame["PLANT_ID"] == int(plant_id)
            ]

        if unusual_only:

            frame = frame[
                frame["is_unusual_deviation"]
                .astype(str)
                .str.lower()
                .eq("true")
            ]

        frame = (
            frame
            .sort_values(
                "target_time",
                ascending=False
            )
            .head(limit)
        )

        records = json.loads(
            frame.to_json(
                orient="records",
                date_format="iso"
            )
        )

        return {

            "source": "Held-out historical test period",

            "plant_id": plant_id,

            "count": len(records),

            "records": records,

            "note": (
                "A deviation is a signal to investigate, "
                "not proof of an equipment fault."
            )

        }

    except HTTPException:
        raise

    except Exception as exc:

        logging.exception(
            "Anomaly report failed for plant_id=%s",
            plant_id
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Anomaly report processing failed: "
                f"{str(exc)}"
            )
        ) from exc


# ============================================================
# DEVIATION ANALYSIS
# ============================================================

@app.get("/analysis/deviations")
def deviation_summary():

    if not DEVIATION_SUMMARY_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail=(
                "Deviation analysis not found. "
                "Run model.py training first."
            )
        )

    return json.loads(
        DEVIATION_SUMMARY_PATH.read_text(
            encoding="utf-8"
        )
    )


# ============================================================
# ASSOCIATION ANALYSIS
# ============================================================

@app.get("/analysis/associations")
def deviation_associations():

    files = {

        "by_hour":
            MODEL_PATH.parent / "deviations_by_hour.csv",

        "by_irradiation_band":
            MODEL_PATH.parent / "deviations_by_irradiation_band.csv",

        "versus_environmental_outliers":
            MODEL_PATH.parent /
            "deviations_vs_environmental_outliers.csv",

    }

    result = {}

    for key, path in files.items():

        if not path.exists():

            raise HTTPException(
                status_code=404,
                detail=(
                    "Association reports not found. "
                    "Run model.py training first."
                )
            )

        frame = pd.read_csv(path)

        result[key] = (
            frame
            .astype(object)
            .where(pd.notna(frame), None)
            .to_dict(orient="records")
        )

    return {

        "note": (
            "These are descriptive associations, "
            "not proof of cause or equipment failure."
        ),

        "results": result,

    }


# ============================================================
# MANUAL PREDICTION
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):

    if len(request.history) != HISTORY_LENGTH:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Exactly {HISTORY_LENGTH} readings are required."
            )
        )

    history = [

        reading.model_dump()

        for reading in request.history

    ]

    return _run_prediction(history)


# ============================================================
# SAMPLE PREDICTION
# ============================================================

@app.get("/predict/sample/{plant_id}")
def predict_sample(plant_id: int):

    _validate_plant(plant_id)

    history = _latest_contiguous_history(
        plant_id
    )

    result = _run_prediction(
        history
    )

    result["data_source"] = (
        "Bundled historical dataset (demonstration)"
    )

    return result


# ============================================================
# NEW: TIME-MATCHED FORECAST ENDPOINT
# ============================================================

@app.get("/predict/time/{plant_id}")
def predict_at_time(
    plant_id: int,

    time: str = Query(
        ...,
        description="Target quarter-hour in HH:MM format"
    ),

    date: str | None = Query(
        default=None,
        description="Requested date in YYYY-MM-DD format"
    ),
):

    """
    Generate a time-matched recursive forecast
    for the requested plant and target time.
    """

    _validate_plant(plant_id)

    requested_date = (
        date
        or pd.Timestamp.now().date().isoformat()
    )

    return _forecast_to_time(
        plant_id,
        requested_date,
        time
    )


# ============================================================
# ANOMALY DIAGNOSTICS
# ============================================================

@app.get("/diagnostics/anomalies")
def anomaly_diagnostics():

    if not DEVIATIONS_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="Deviation report not found."
        )

    try:

        frame = pd.read_csv(
            DEVIATIONS_PATH
        )

        ids = pd.to_numeric(
            frame["PLANT_ID"],
            errors="coerce"
        )

        flags = (
            frame["is_unusual_deviation"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not inspect ML deviation report: "
                f"{exc}"
            )
        ) from exc

    return {

        "source": "Held-out historical ML evaluation report",

        "total_records": int(len(frame)),

        "plants": {

            str(pid): {

                "records": int(
                    (ids == pid).sum()
                ),

                "unusual_deviations": int(
                    (flags & (ids == pid)).sum()
                ),

            }

            for pid in SUPPORTED_PLANT_IDS

        },

    }


# ============================================================
# CORS CONFIGURATION
# ============================================================

app = CORSMiddleware(

    app=app,

    allow_origins=["*"],

    allow_credentials=False,

    allow_methods=["*"],

    allow_headers=["*"],

)
