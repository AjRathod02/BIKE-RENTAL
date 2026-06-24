"""Streamlit app — Bike Rental Demand Prediction."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_DEPLOY_DIR = Path(__file__).resolve().parent
if str(_DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_DIR))

from predict import predict_demand

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
ROOT = MODEL_DIR.parent
MODEL_PATH = MODEL_DIR / "bike_demand_model.joblib"

st.set_page_config(
    page_title="Bike Rental Demand Predictor",
    page_icon="🚲",
    layout="wide",
)

st.title("🚲 Bike Rental Demand Predictor")
st.caption("Predict hourly bike demand using weather, season, and calendar features.")

if not MODEL_PATH.exists():
    dataset = ROOT / "Dataset.csv"
    if dataset.exists():
        with st.spinner("Training model (first launch — about 1 minute)..."):
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from train_models import main as train_main

            train_main()
    else:
        st.error("Model not found and Dataset.csv is missing. Run Task 7 in the notebook.")
        st.stop()

try:
    with open(MODEL_DIR / "metadata.json") as f:
        meta = json.load(f)
except FileNotFoundError:
    st.error("Model not found. Run the notebook (Task 7) first to train and save the model.")
    st.stop()

best_model = meta["model_name"]
metrics = meta.get("metrics", {})
all_models = meta.get("all_models", {})

st.sidebar.header("Scenario Inputs")
yr = st.sidebar.selectbox("Year", [2011, 2012], index=1)
mnth = st.sidebar.slider("Month", 1, 12, 6)
hr = st.sidebar.slider("Hour", 0, 23, 8)
holiday = st.sidebar.selectbox("Holiday", [0, 1], format_func=lambda x: "Yes" if x else "No")
weekday = st.sidebar.slider("Weekday (0=Sun)", 0, 6, 1)
workingday = st.sidebar.selectbox("Working Day", [0, 1], format_func=lambda x: "Yes" if x else "No")
temp = st.sidebar.slider("Temperature (norm.)", 0.0, 1.0, 0.68, 0.01)
atemp = st.sidebar.slider("Feels-like temp (norm.)", 0.0, 1.0, 0.67, 0.01)
hum = st.sidebar.slider("Humidity (norm.)", 0.0, 1.0, 0.45, 0.01)
windspeed = st.sidebar.slider("Wind speed (norm.)", 0.0, 1.0, 0.12, 0.01)
season = st.sidebar.selectbox("Season", ["spring", "summer", "fall", "winter"], index=1)
weathersit = st.sidebar.selectbox(
    "Weather",
    ["Clear", "Mist", "Light Snow", "Heavy Rain"],
    index=0,
)

input_data = {
    "yr": yr,
    "mnth": mnth,
    "hr": hr,
    "holiday": holiday,
    "weekday": weekday,
    "workingday": workingday,
    "temp": temp,
    "atemp": atemp,
    "hum": hum,
    "windspeed": windspeed,
    "season": season,
    "weathersit": weathersit,
}

col_pred, col_info = st.columns([1, 1])

with col_pred:
    st.subheader("Prediction")
    if st.button("Predict Demand", type="primary"):
        result = predict_demand(input_data)
        st.metric("Predicted Demand", f"{result['predicted_demand']} bikes/hour")
        st.success(f"Model used: **{result['model']}**")

with col_info:
    st.subheader("Deployed Model")
    st.metric("Best Model", best_model)
    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{metrics.get('MAE', 0):.1f}")
        m2.metric("RMSE", f"{metrics.get('RMSE', 0):.1f}")
        m3.metric("R²", f"{metrics.get('R2', 0):.3f}")

st.divider()
st.subheader("Model Comparison — All 6 Models (Tuned)")

if all_models:
    compare_df = (
        pd.DataFrame(all_models)
        .T[["MAE", "MSE", "RMSE", "R2", "CV_RMSE"]]
        .sort_values("RMSE")
        .round(3)
    )
    compare_df["Rank"] = range(1, len(compare_df) + 1)
    compare_df = compare_df[["Rank", "MAE", "MSE", "RMSE", "R2", "CV_RMSE"]]

    def highlight_best(row):
        return [
            "background-color: #d4edda; font-weight: bold"
            if row.name == best_model
            else ""
        ] * len(row)

    st.dataframe(
        compare_df.style.apply(highlight_best, axis=1),
        width="stretch",
    )

    chart_df = compare_df[["RMSE", "R2"]].reset_index().rename(columns={"index": "Model"})
    c1, c2 = st.columns(2)
    with c1:
        st.bar_chart(chart_df.set_index("Model")["RMSE"])
        st.caption("RMSE — lower is better")
    with c2:
        st.bar_chart(chart_df.set_index("Model")["R2"])
        st.caption("R² — higher is better")
else:
    st.info("Run the notebook to generate model comparison metrics.")
