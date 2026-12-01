
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from backend.model import (
        HISTORY_LENGTH, SUPPORTED_PLANT_IDS, aggregate_to_plant,
        load_artifact, predict_from_history, read_solar_csv,
    )
except ModuleNotFoundError:
    from model import (
        HISTORY_LENGTH, SUPPORTED_PLANT_IDS, aggregate_to_plant,
        load_artifact, predict_from_history, read_solar_csv,
    )

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODEL_PATH = BASE_DIR / "ml_models" / "model.pkl"
DATASET_DIR = PROJECT_DIR / "dataset"
METRICS_PATH = MODEL_PATH.parent / "test_metrics_by_plant.csv"
DEVIATIONS_PATH = MODEL_PATH.parent / "deviation_analysis_test.csv"
DEVIATION_SUMMARY_PATH = MODEL_PATH.parent / "deviation_analysis_summary.json"

artifact = load_artifact(MODEL_PATH)

app = FastAPI(
    title="SolarIQ ML Prediction API",
    description="Database-free 15-minute plant-level AC_POWER forecasting API.",
    version="1.0.0",
)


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


def _validate_plant(plant_id: int):
    if plant_id not in SUPPORTED_PLANT_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported plant_id. Supported IDs: {list(SUPPORTED_PLANT_IDS)}",
        )


def _run_prediction(history):
    try:
        return predict_from_history(history, artifact)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _latest_contiguous_history(plant_id: int):
    filename = "Plant_1_Merged.csv" if plant_id == 4135001 else "Plant_2_Merged.csv"
    csv_path = DATASET_DIR / filename

    if not csv_path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {filename}")

    inverter_data = read_solar_csv(csv_path)
    plant_data = aggregate_to_plant(inverter_data)
    plant_data = plant_data.sort_values("DATE_TIME").reset_index(drop=True)

    timestamps = pd.to_datetime(plant_data["DATE_TIME"])

    for end in range(len(plant_data), HISTORY_LENGTH - 1, -1):
        start = end - HISTORY_LENGTH
        block = plant_data.iloc[start:end].copy()

        differences = (
            timestamps.iloc[start + 1:end].reset_index(drop=True)
            - timestamps.iloc[start:end - 1].reset_index(drop=True)
        )

        if len(block) == HISTORY_LENGTH and (
            differences == pd.Timedelta(minutes=15)
        ).all():
            records = []

            for row in block.itertuples(index=False):
                records.append({
                    "timestamp": row.DATE_TIME.isoformat(),
                    "ac_power": float(row.AC_POWER),
                    "dc_power": float(row.DC_POWER),
                    "ambient_temperature": float(row.AMBIENT_TEMPERATURE),
                    "module_temperature": float(row.MODULE_TEMPERATURE),
                    "irradiation": float(row.IRRADIATION),
                    "inverter_count": int(row.INVERTER_COUNT),
                })

            return records

    raise HTTPException(
        status_code=422,
        detail=f"No block of {HISTORY_LENGTH} consecutive 15-minute readings found for plant {plant_id}.",
    )


@app.get("/")
def home():
    return {
        "message": "SolarIQ ML API is running",
        "model": artifact["model_name"],
        "forecast_horizon_minutes": artifact["forecast_horizon_minutes"],
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.get("/model-info")
def model_info():
    return {
        "model": artifact["model_name"],
        "target": artifact["target"],
        "prediction_level": artifact["prediction_level"],
        "forecast_horizon_minutes": artifact["forecast_horizon_minutes"],
        "history_length": HISTORY_LENGTH,
        "input_feature_count": len(artifact["feature_columns"]),
        "input_features": artifact["feature_columns"],
        "plant_id_used_as_model_feature": "PLANT_ID" in artifact["feature_columns"],
        "supported_plants": list(SUPPORTED_PLANT_IDS),
    }


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Test metrics file not found.")

    return pd.read_csv(METRICS_PATH).to_dict(orient="records")



@app.get("/anomalies")
def anomalies(
    plant_id: int | None = Query(default=None),
    unusual_only: bool = Query(default=True),
    limit: int = Query(default=200, ge=1, le=5000),
):
    import json

    if not DEVIATIONS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Deviation report not found."
        )

    try:
        frame = pd.read_csv(DEVIATIONS_PATH)

        required = [
            "PLANT_ID",
            "target_time",
            "is_unusual_deviation"
        ]

        missing = [col for col in required if col not in frame.columns]

        if missing:
            raise HTTPException(
                status_code=500,
                detail=f"Missing report columns: {missing}"
            )

        frame["PLANT_ID"] = pd.to_numeric(
            frame["PLANT_ID"], errors="coerce"
        )

        if plant_id is not None:
            _validate_plant(plant_id)
            frame = frame[
                frame["PLANT_ID"] == int(plant_id)
            ]

        if unusual_only:
            frame = frame[
                frame["is_unusual_deviation"]
                .astype(str).str.lower().eq("true")
            ]

        frame = frame.sort_values(
            "target_time", ascending=False
        ).head(limit)

        # Safely convert NaN, NaT and Pandas values to JSON.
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
        import logging
        logging.exception(
            "Anomaly report failed for plant_id=%s", plant_id
        )
        raise HTTPException(
            status_code=500,
            detail=f"Anomaly report processing failed: {str(exc)}"
        ) from exc



@app.get("/analysis/deviations")
def deviation_summary():
    if not DEVIATION_SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Deviation analysis not found. Run model.py training first."
        )

    import json
    return json.loads(
        DEVIATION_SUMMARY_PATH.read_text(encoding="utf-8")
    )


@app.get("/analysis/associations")
def deviation_associations():
    files = {
        "by_hour": MODEL_PATH.parent / "deviations_by_hour.csv",
        "by_irradiation_band": MODEL_PATH.parent / "deviations_by_irradiation_band.csv",
        "versus_environmental_outliers": MODEL_PATH.parent / "deviations_vs_environmental_outliers.csv",
    }

    result = {}

    for key, path in files.items():
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail="Association reports not found. Run model.py training first."
            )

        frame = pd.read_csv(path)
        result[key] = frame.astype(object).where(
            pd.notna(frame), None
        ).to_dict(orient="records")

    return {
        "note": "These are descriptive associations, not proof of cause or equipment failure.",
        "results": result,
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    if len(request.history) != HISTORY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Exactly {HISTORY_LENGTH} readings are required.",
        )

    history = [
        reading.model_dump() for reading in request.history
    ]

    return _run_prediction(history)


@app.get("/predict/sample/{plant_id}")
def predict_sample(plant_id: int):
    _validate_plant(plant_id)

    history = _latest_contiguous_history(plant_id)
    result = _run_prediction(history)

    result["data_source"] = (
        "Bundled historical dataset (demonstration)"
    )

    return result


@app.get("/diagnostics/anomalies")
def anomaly_diagnostics():
    if not DEVIATIONS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Deviation report not found."
        )

    try:
        frame = pd.read_csv(DEVIATIONS_PATH)
        ids = pd.to_numeric(frame["PLANT_ID"], errors="coerce")
        flags = (
            frame["is_unusual_deviation"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not inspect ML deviation report: {exc}"
        ) from exc

    return {
        "source": "Held-out historical ML evaluation report",
        "total_records": int(len(frame)),
        "plants": {
            str(pid): {
                "records": int((ids == pid).sum()),
                "unusual_deviations": int(
                    (flags & (ids == pid)).sum()
                ),
            }
            for pid in SUPPORTED_PLANT_IDS
        },
    }


app = CORSMiddleware(
    app=app,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
a