
from pathlib import Path
from fastapi.responses import FileResponse
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent

# Load both trained models
regression_model = joblib.load(
    BASE_DIR / "models" / "tuned_random_forest.pkl"
)

classifier_model = joblib.load(
    BASE_DIR / "models" / "congestion_classifier.pkl"
)

# Recreate the exact classification thresholds from training data
y_train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "y_train.csv"
)

high_threshold = y_train["target_15min"].quantile(0.20)
moderate_threshold = y_train["target_15min"].quantile(0.50)

app = FastAPI(
    title="Traffic Congestion Prediction API",
    description="Predict future traffic speed and congestion.",
    version="2.0"
)


class TrafficInput(BaseModel):
    speed: float
    speed_lag_1: float
    speed_lag_2: float
    speed_lag_3: float
    speed_lag_6: float
    speed_lag_12: float
    rolling_mean_3: float
    rolling_mean_6: float
    rolling_mean_12: float
    hour: int
    day_of_week: int
    is_weekend: int


def prepare_input(data):
    return pd.DataFrame([data.model_dump()])


@app.get("/")
def home():
    return {
        "message": "Traffic Prediction API is running!",
        "available_models": [
            "Speed Regression",
            "Congestion Classification"
        ]
    }


@app.post("/predict")
def predict_traffic(data: TrafficInput):
    input_data = prepare_input(data)

    prediction = regression_model.predict(input_data)[0]

    return {
        "predicted_speed_mph": round(float(prediction), 2),
        "prediction_horizon": "15 minutes"
    }


@app.post("/classify")
def classify_traffic(data: TrafficInput):
    input_data = prepare_input(data)

    prediction = classifier_model.predict(input_data)[0]

    return {
        "congestion_category": str(prediction),
        "prediction_horizon": "15 minutes",
        "classification_thresholds_mph": {
            "high_congestion_max": round(float(high_threshold), 2),
            "moderate_congestion_max": round(float(moderate_threshold), 2)
        }
    }


@app.get("/dashboard")
def dashboard():
    html_file = Path(__file__).resolve().parent.parent / \
        "static" / "index.html"
    return FileResponse(html_file)
