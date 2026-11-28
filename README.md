# SolarIQ – Solar Power Forecasting & Deviation Analysis API

This package contains the two-plant SolarIQ ML backend, its retrained model, datasets, and evaluation/analysis outputs.

## What the project does

1. **Forecasts generation:** predicts plant-level AC power 15 minutes ahead.
2. **Compares regression models:** evaluates available candidates and selects the model with the lowest validation RMSE.
3. **Evaluates unseen time periods:** uses a chronological 70% train / 15% validation / 15% test split, with a 15-minute purge at partition boundaries.
4. **Flags unusual deviations:** compares actual test-period generation with model estimates. The threshold is the 95th percentile of absolute validation errors, calculated separately for each plant.
5. **Investigates possible associations:** summarizes deviations by hour, irradiation band, and unusual environmental readings. IQR limits are learned from training data only.

**Important:** A large prediction difference is a signal for investigation, not proof of an equipment fault. The supplied dataset has irradiation and temperature measurements, but no explicit cloud, rainfall, wind, or humidity fields; those factors cannot be assessed from this dataset.

## Important faculty-requested change: PLANT_ID

- `PLANT_ID` **remains in the original dataset**.
- `PLANT_ID` is **not included in the Random Forest input features**.
- It is retained for separating Plant 1 and Plant 2, plant-wise evaluation, API plant selection, and reporting.
- The newly generated `model.pkl` was trained with 33 input features and its saved feature list is stored inside the artifact.
- The API reads the exact feature list from the artifact. It still accepts/uses `plant_id` to identify which plant's 97-reading history is being forecast; that identifier is not passed to the estimator as an input feature.

## Dataset and model

- Plant 1 ID: `4135001`
- Plant 2 ID: `4136001`
- Prediction target: plant-level `AC_POWER`
- Forecast horizon: 15 minutes
- Selected model: Random Forest (lowest validation RMSE among the candidates evaluated)
- Model artifact: `backend/ml_models/model.pkl`
- Required inference history: 97 consecutive 15-minute plant readings (current reading plus 24 hours of history for lag features).

The sample prediction endpoint uses the latest suitable historical data in the bundled CSV files. It is a demonstration, not live plant telemetry.

## Run locally on Windows

Open PowerShell or Command Prompt in the extracted project folder:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cd backend
uvicorn main:app --reload
```

Open interactive API documentation at `http://127.0.0.1:8000/docs`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API and model status |
| GET | `/health` | Health check |
| GET | `/model-info` | Model, target, horizon, input feature list and supported plants |
| GET | `/metrics` | Held-out test metrics by plant |
| GET | `/predict/sample/4135001` | Demonstration forecast for Plant 1 |
| GET | `/predict/sample/4136001` | Demonstration forecast for Plant 2 |
| POST | `/predict` | Forecast from supplied 97-reading history |
| GET | `/anomalies` | Unusual deviations from held-out historical test period |
| GET | `/anomalies?plant_id=4135001` | Unusual deviations for one plant |
| GET | `/anomalies?unusual_only=false&limit=500` | All test-period comparison rows |
| GET | `/analysis/deviations` | Deviation threshold and summary |
| GET | `/analysis/associations` | Hour, irradiation-band and environmental-outlier summaries |

The `/anomalies` and `/analysis/*` endpoints return historical evaluation analysis, not real-time fault alerts.

## Retrain the model and regenerate reports

From the project root, install optional packages to evaluate all included candidates:

```powershell
pip install -r requirements-training.txt
python -m backend.model --train --plant1 dataset/Plant_1_Merged.csv --plant2 dataset/Plant_2_Merged.csv --output-dir backend/ml_models
```

The command regenerates `model.pkl`, `model_metadata.json`, model comparison, plant-wise metrics, test predictions, feature importance, and deviation-analysis reports. The training script deliberately excludes `PLANT_ID` from model inputs. Run training again after changing training features or settings before deploying the API.

## Main generated files

- `backend/ml_models/model.pkl` – trained estimator, imputer and exact input feature list.
- `backend/ml_models/model_metadata.json` – model version and explicit feature contract.
- `backend/ml_models/model_comparison.csv` – validation/test comparison of regression candidates.
- `backend/ml_models/test_metrics_by_plant.csv` – held-out metrics for each plant.
- `backend/ml_models/test_predictions.csv` – actual and predicted values on unseen test period.
- `backend/ml_models/feature_importance.csv` – Random Forest feature importance.
- `backend/ml_models/deviation_analysis_test.csv` – row-level deviations, thresholds, environmental IQR flags and review status.
- `backend/ml_models/deviation_analysis_summary.json` – per-plant thresholds and overall deviation counts.
- `backend/ml_models/deviations_by_hour.csv` – descriptive hourly association.
- `backend/ml_models/deviations_by_irradiation_band.csv` – descriptive association by irradiation band.
- `backend/ml_models/deviations_vs_environmental_outliers.csv` – comparison with unusual environmental readings.
- `backend/ml_models/training_summary.json` – split sizes and model evaluation summary.

## Deployment on Render

- Root directory: project root (the folder containing `requirements.txt`)
- Build command: `pip install -r requirements.txt`
- Start command: `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`

Push the updated files to the same GitHub branch connected to the existing Render service. With Auto-Deploy enabled, Render redeploys the existing service and retains its public URL. The bundled sample endpoint remains based on historical data until a live telemetry source is connected.
