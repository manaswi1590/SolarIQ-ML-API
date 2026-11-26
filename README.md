# SolarIQ — Database-Free ML API

This deployment package exposes the existing trained solar forecasting model through FastAPI. **MySQL, SQLAlchemy, and database setup are not required.**

## Model
- Model artifact: `backend/ml_models/model.pkl` (existing trained model; not retrained)
- Selected model: Random Forest
- Prediction target: plant-level `AC_POWER`
- Forecast horizon: 15 minutes
- Input: 97 consecutive plant-level readings at 15-minute intervals
- Supported plant IDs: `4135001` (Plant 1), `4136001` (Plant 2)

The bundled CSVs are historical data. The sample endpoint produces a demonstration forecast from the latest contiguous historical window, not a live forecast from current plant telemetry.

## Run locally (Windows)
From the project root:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cd backend
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs`.

## Test with Postman
1. Create a GET request to `http://127.0.0.1:8000/health`.
2. Create a GET request to `http://127.0.0.1:8000/model-info`.
3. Test a prediction without manually preparing 97 readings:
   - GET `http://127.0.0.1:8000/predict/sample/4135001`
   - GET `http://127.0.0.1:8000/predict/sample/4136001`
4. Retrieve held-out test metrics:
   - GET `http://127.0.0.1:8000/metrics`

For a custom prediction, send POST `http://127.0.0.1:8000/predict` with JSON body:

```json
{
  "history": [
    {
      "timestamp": "2020-06-17T00:00:00",
      "plant_id": 4135001,
      "ac_power": 0.0,
      "dc_power": 0.0,
      "ambient_temperature": 25.0,
      "module_temperature": 25.0,
      "irradiation": 0.0,
      "inverter_count": 22
    }
  ]
}
```

The `history` array must contain exactly 97 readings, ordered oldest first, with consecutive 15-minute timestamps. The single item above is only an example of the required item structure, not a complete valid request.

## Accuracy
`GET /metrics` returns the model's existing held-out test metrics for each plant from `backend/test_metrics_by_plant.csv`. These are evaluation results saved during model training; they are not calculated from a single Postman prediction.

## Deployment
Deploy this folder as a Python web service (for example, on Render):
- Build command: `pip install -r requirements.txt`
- Start command: `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`

After deployment, use the service's public URL in place of `http://127.0.0.1:8000`.

## Project structure
- `backend/main.py` — ASGI entry point
- `backend/ml_api.py` — database-free API endpoints
- `backend/model.py` — original feature engineering and prediction code
- `backend/ml_models/model.pkl` — existing trained model artifact
- `backend/test_metrics_by_plant.csv` — held-out evaluation metrics
- `dataset/` — original historical plant datasets
