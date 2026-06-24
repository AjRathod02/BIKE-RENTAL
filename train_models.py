"""Train all 6 models and save artifacts (mirrors notebook Tasks 3-7)."""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "Dataset.csv"
TARGET = "cnt"
MAX_MODEL_MB = 90  # GitHub file limit is 100 MB


def evaluate(y_true, y_pred, name):
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def deployment_params(model):
    """Shrink large tree ensembles so the .joblib fits GitHub's 100 MB limit."""
    params = model.get_params()
    if isinstance(model, RandomForestRegressor):
        params["n_estimators"] = min(int(params.get("n_estimators", 100)), 100)
        if params.get("max_depth") is None:
            params["max_depth"] = 15
        else:
            params["max_depth"] = min(int(params["max_depth"]), 15)
        params["n_jobs"] = -1
    return params


def save_model(model, path):
    joblib.dump(model, path, compress=3)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Saved {path} ({size_mb:.1f} MB)")
    return size_mb


def main():
    df = pd.read_csv(DATA_PATH)
    data = df.copy()
    data["dteday"] = pd.to_datetime(data["dteday"], format="%d-%m-%Y", errors="coerce")
    data["season"] = data["season"].replace({"springer": "spring"})
    data["holiday"] = data["holiday"].map({"No": 0, "Yes": 1})
    data["workingday"] = data["workingday"].map({"Working Day": 1, "No work": 0})
    data.drop(columns=["instant"], inplace=True)

    num_cols_imp = ["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt", "yr", "mnth", "hr", "weekday"]
    cat_cols_imp = ["season", "weathersit", "workingday", "holiday"]
    for c in num_cols_imp:
        numeric = pd.to_numeric(data[c], errors="coerce")
        data[c] = numeric.fillna(numeric.median())
    for c in cat_cols_imp:
        data[c] = data[c].fillna(data[c].mode()[0])

    df = data

    df["is_weekend"] = df["weekday"].isin([0, 6]).astype(int)
    df["is_peak_hour"] = df["hr"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    df["is_night"] = df["hr"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    df["bad_weather"] = df["weathersit"].isin(["Light Snow", "Heavy Rain"]).astype(int)
    df["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24)
    df["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24)
    df["mnth_sin"] = np.sin(2 * np.pi * df["mnth"] / 12)
    df["mnth_cos"] = np.cos(2 * np.pi * df["mnth"] / 12)

    X = pd.get_dummies(df, columns=["season", "weathersit"], drop_first=True)
    features = [c for c in X.columns if c not in ["dteday", "casual", "registered", TARGET]]
    X = X[features]
    y = df[TARGET]

    scale_cols = ["temp", "atemp", "hum", "windspeed", "hr_sin", "hr_cos", "mnth_sin", "mnth_cos"]
    scaler = StandardScaler()

    X_train = X[X["yr"] == 2011].copy()
    X_test = X[X["yr"] == 2012].copy()
    y_train = y[X["yr"] == 2011]
    y_test = y[X["yr"] == 2012]

    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols] = scaler.transform(X_test[scale_cols])

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate(y_test, model.predict(X_test), name))
    results_df = pd.DataFrame(results).set_index("Model")

    sample = X_train.sample(min(3000, len(X_train)), random_state=42)
    y_sample = y_train.loc[sample.index]

    grids = {
        "Linear Regression": (LinearRegression(), {}),
        "Ridge Regression": (Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0]}),
        "KNN Regressor": (
            KNeighborsRegressor(),
            {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
        ),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=42),
            {"max_depth": [5, 10, 15], "min_samples_leaf": [1, 2, 5]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [10, 20]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {"n_estimators": [100, 200], "learning_rate": [0.1, 0.2], "max_depth": [3, 5]},
        ),
    }

    tuned = {}
    tuned_results = []
    for name, (est, params) in grids.items():
        print(f"Tuning {name}...")
        if params:
            gs = GridSearchCV(est, params, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1)
            gs.fit(sample, y_sample)
            best = gs.best_estimator_
            cv_rmse = -gs.best_score_
        else:
            cv_scores = cross_val_score(
                est, sample, y_sample, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1
            )
            cv_rmse = -cv_scores.mean()
            best = est

        best.fit(X_train, y_train)
        tuned[name] = best
        r = evaluate(y_test, best.predict(X_test), name)
        r["CV_RMSE"] = cv_rmse
        tuned_results.append(r)
        print(f"  CV RMSE: {cv_rmse:.1f} | Test RMSE: {r['RMSE']:.1f}")

    tuned_df = pd.DataFrame(tuned_results).set_index("Model")
    best_name = tuned_df["RMSE"].idxmin()
    best_model = tuned[best_name]
    y_pred = best_model.predict(X_test)

    print("\n=== Baseline Results (6 Models) ===")
    print(results_df.round(3).to_string())
    print("\n=== Tuned Results (6 Models) ===")
    print(tuned_df.round(3).to_string())
    print(f"\nBest Model: {best_name}")

    os.makedirs("models", exist_ok=True)
    X_full = X.copy()
    full_scaler = StandardScaler()
    X_full[scale_cols] = full_scaler.fit_transform(X[scale_cols])

    final_model = best_model.__class__(**deployment_params(best_model))
    final_model.fit(X_full, y)

    model_path = "models/bike_demand_model.joblib"
    size_mb = save_model(final_model, model_path)
    if size_mb > MAX_MODEL_MB and isinstance(final_model, RandomForestRegressor):
        print("Model still too large; switching deploy model to Gradient Boosting.")
        gb_params = deployment_params(tuned["Gradient Boosting"])
        final_model = GradientBoostingRegressor(**gb_params)
        final_model.fit(X_full, y)
        best_name = "Gradient Boosting"
        y_pred = final_model.predict(X_test)
        size_mb = save_model(final_model, model_path)

    joblib.dump(full_scaler, "models/scaler.joblib", compress=3)

    metadata = {
        "model_name": best_name,
        "features": features,
        "scale_cols": scale_cols,
        "target": TARGET,
        "metrics": {
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "R2": float(r2_score(y_test, y_pred)),
        },
        "all_models": {
            name: {k: float(v) for k, v in row.items() if k != "Model"}
            for name, row in tuned_df.reset_index().set_index("Model").to_dict("index").items()
        },
        "baseline_models": {
            name: {k: float(v) for k, v in row.items() if k != "Model"}
            for name, row in results_df.reset_index().set_index("Model").to_dict("index").items()
        },
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved models/bike_demand_model.joblib ({size_mb:.1f} MB), scaler.joblib, metadata.json")


if __name__ == "__main__":
    main()
