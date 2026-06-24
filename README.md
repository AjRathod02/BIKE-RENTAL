# Bike-Sharing Rental Demand Prediction

Predict hourly bike rental demand using weather, season, and calendar features.

## Project Structure

```
Bike rental/
├── Dataset.csv                    # Raw data
├── bike_rental_analysis.ipynb     # Main notebook (all 7 tasks)
├── Bike_Rental_Presentation.pptx    # Presentation slides
├── requirements.txt
├── models/                        # Saved model (after running notebook)
└── deployment/
    ├── app.py                     # Flask API
    └── predict.py                 # Prediction utility
```

## Quick Start

### 1. Install packages
```bash
pip install -r requirements.txt
```

### 2. Run the notebook
Open `bike_rental_analysis.ipynb` → **Run All**

### 3. Start the API
```bash
python deployment/app.py
```

### 4. Test prediction
```bash
python deployment/predict.py
```

## 7 Project Tasks

| # | Task | Notebook Section |
|---|------|-----------------|
| 1 | EDA | Task 1 |
| 2 | Data Visualization | Task 2 |
| 3 | Feature Engineering | Task 3 |
| 4 | Model Building | Task 4 |
| 5 | Hyperparameter Tuning | Task 5 |
| 6 | Model Evaluation | Task 6 |
| 7 | Model Deployment | Task 7 |

## Presentation

Open **`Bike_Rental_Presentation.pptx`** (or `_v2.pptx` if the file was open) — 30 professional slides with real analysis charts.

To regenerate slides:
```bash
python create_presentation.py
```
Charts are saved in `presentation_assets/` folder.

## API Usage

**POST** `http://localhost:5000/predict`

```json
{
  "yr": 2012, "mnth": 6, "hr": 8,
  "holiday": 0, "weekday": 1, "workingday": 1,
  "temp": 0.68, "atemp": 0.67, "hum": 0.45, "windspeed": 0.12,
  "season": "summer", "weathersit": "Clear"
}
```

**Response:**
```json
{"predicted_demand": 600.4, "unit": "bikes/hour", "model": "Gradient Boosting"}
```

## Results

| Metric | Value |
|--------|-------|
| Best Model | Gradient Boosting |
| RMSE | ~122 bikes/hour |
| R² | ~0.65 |
