"""Bike rental demand prediction utilities."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def load_artifacts():
    model = joblib.load(MODEL_DIR / "bike_demand_model.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    with open(MODEL_DIR / "metadata.json") as f:
        metadata = json.load(f)
    return model, scaler, metadata


def engineer_features(raw: dict) -> pd.DataFrame:
    """Transform raw input into model-ready features."""
    df = pd.DataFrame([raw])

    df["is_weekend"] = df["weekday"].isin([0, 6]).astype(int)
    df["is_peak_hour"] = df["hr"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    df["is_night"] = df["hr"].isin([0, 1, 2, 3, 4, 5]).astype(int)

    df["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24)
    df["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24)
    df["mnth_sin"] = np.sin(2 * np.pi * df["mnth"] / 12)
    df["mnth_cos"] = np.cos(2 * np.pi * df["mnth"] / 12)

    df["temp_hum_interaction"] = df["temp"] * df["hum"]
    df["feels_like_diff"] = df["atemp"] - df["temp"]
    df["bad_weather"] = df["weathersit"].isin(["Light Snow", "Heavy Rain"]).astype(int)

    df = pd.get_dummies(df, columns=["season", "weathersit"], drop_first=True)
    return df


def predict_demand(raw_input: dict) -> dict:
    model, scaler, metadata = load_artifacts()
    feature_cols = metadata["feature_cols"]
    num_scale_cols = metadata["num_scale_cols"]

    df = engineer_features(raw_input)

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    X = df[feature_cols].copy()
    X[num_scale_cols] = scaler.transform(X[num_scale_cols])

    prediction = float(model.predict(X)[0])
    return {
        "predicted_demand": round(max(0, prediction), 1),
        "model": metadata["model_name"],
        "unit": "bikes/hour",
    }


if __name__ == "__main__":
    sample = {
        "yr": 2012,
        "mnth": 6,
        "hr": 8,
        "holiday": 0,
        "weekday": 1,
        "workingday": 1,
        "temp": 0.68,
        "atemp": 0.67,
        "hum": 0.45,
        "windspeed": 0.12,
        "season": "summer",
        "weathersit": "Clear",
    }
    result = predict_demand(sample)
    print(f"Predicted demand: {result['predicted_demand']} {result['unit']}")
