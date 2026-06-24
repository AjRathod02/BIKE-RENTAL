"""Simple prediction utility for bike rental demand."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def predict_demand(input_data: dict) -> dict:
    model = joblib.load(MODEL_DIR / "bike_demand_model.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    with open(MODEL_DIR / "metadata.json") as f:
        meta = json.load(f)

    features = meta["features"]
    scale_cols = meta["scale_cols"]

    row = pd.DataFrame([input_data])
    row["is_weekend"] = row["weekday"].isin([0, 6]).astype(int)
    row["is_peak_hour"] = row["hr"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    row["is_night"] = row["hr"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    row["bad_weather"] = row["weathersit"].isin(["Light Snow", "Heavy Rain"]).astype(int)
    row["hr_sin"] = np.sin(2 * np.pi * row["hr"] / 24)
    row["hr_cos"] = np.cos(2 * np.pi * row["hr"] / 24)
    row["mnth_sin"] = np.sin(2 * np.pi * row["mnth"] / 12)
    row["mnth_cos"] = np.cos(2 * np.pi * row["mnth"] / 12)
    row = pd.get_dummies(row, columns=["season", "weathersit"], drop_first=True)

    for col in features:
        if col not in row.columns:
            row[col] = 0
    row = row[features]
    row[scale_cols] = scaler.transform(row[scale_cols])

    demand = float(model.predict(row)[0])
    return {
        "predicted_demand": round(max(0, demand), 1),
        "unit": "bikes/hour",
        "model": meta["model_name"],
    }


if __name__ == "__main__":
    sample = {
        "yr": 2012, "mnth": 6, "hr": 8, "holiday": 0, "weekday": 1, "workingday": 1,
        "temp": 0.68, "atemp": 0.67, "hum": 0.45, "windspeed": 0.12,
        "season": "summer", "weathersit": "Clear",
    }
    result = predict_demand(sample)
    print(f"Predicted: {result['predicted_demand']} {result['unit']}")
