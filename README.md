# Traffic Congestion Prediction Engine

A machine-learning project that predicts traffic speed 15 minutes ahead and classifies the expected congestion level. The project uses historical traffic-speed data from the METR-LA dataset and provides a FastAPI backend with an interactive web dashboard.

## Dashboard Preview

![Traffic Congestion Prediction Dashboard](static/dashboard.png)

## Model Performance

The Traffic Congestion Prediction system was evaluated using four regression approaches.

| Model                  |        MAE |   RMSE |
| ---------------------- | ---------: | -----: |
| Persistence Baseline   |     1.9165 | 3.5447 |
| Linear Regression      |     1.5880 | 2.9295 |
| Original Random Forest |     1.6100 | 3.0728 |
| Tuned Random Forest    | **1.5357** | 3.0013 |

## Congestion Classification Performance

The classification model predicts three traffic congestion categories:

- High Congestion
- Moderate Congestion
- Low Congestion

### Classification Metrics

| Metric            |  Score |
| ----------------- | -----: |
| Accuracy          | 63.34% |
| Balanced Accuracy | 61.47% |
| Macro F1-score    |  61.8% |

### Class-wise Performance

| Category            | Precision | Recall | F1-score |
| ------------------- | --------: | -----: | -------: |
| High Congestion     |     65.4% |  59.1% |    62.1% |
| Moderate Congestion |     51.2% |  50.1% |    50.6% |
| Low Congestion      |     70.3% |  75.2% |    72.7% |

### Confusion Matrix

| Actual / Predicted | High | Moderate |  Low |
| ------------------ | ---: | -------: | ---: |
| High               |  903 |      399 |  225 |
| Moderate           |  333 |      974 |  637 |
| Low                |  144 |      530 | 2041 |

### Observations

- Low congestion has the strongest classification performance.
- Moderate congestion is the most challenging category to predict.
- The model sometimes confuses moderate congestion with low congestion.
- Further improvements could include feature engineering, class balancing and hyperparameter tuning.

### Key Findings

- Tuned Random Forest achieved the lowest Mean Absolute Error (MAE) of 1.5357.
- Linear Regression achieved the lowest Root Mean Squared Error (RMSE) of 2.9295.
- Both approaches improved upon the persistence baseline.
- Hyperparameter tuning improved Random Forest's MAE.

The models predict traffic speed 15 minutes into the future using historical traffic measurements and engineered time-based features.

## Project objectives

- Prepare historical traffic-speed data for machine learning.
- Engineer time-based and historical-speed features.
- Predict traffic speed 15 minutes into the future.
- Classify the predicted speed into a congestion category.
- Expose predictions through a REST API.
- Display predictions, a speed-trend chart, and recent prediction history in a web dashboard.

## Dataset

This project uses a METR-LA-style traffic dataset containing timestamped readings from 207 traffic sensors.

- Original data shape: **34,272 rows × 208 columns** (timestamp plus 207 sensors).
- Sampling interval: **5 minutes**.
- Selected sensor: **767523**.
- Selected sensor valid readings: **32,124**.
- Selected sensor missing readings: **2,148 (6.27%)**.

The selected sensor was chosen because it had a relatively low percentage of missing readings.

> Dataset note: Include the dataset's original source and license here when publishing the repository. Do not upload the raw dataset unless its license permits redistribution.

## Machine-learning workflow

1. **Data cleaning:** parse timestamps, inspect zero/missing readings, and create missing-data reports.
2. **Sensor selection:** select sensor `767523` for the prediction experiment.
3. **Feature engineering:** create historical lag features, rolling means, and calendar features.
4. **Target creation:** predict traffic speed 15 minutes ahead.
5. **Chronological split:** preserve time order when separating training and test data to avoid training on future observations.
6. **Model training and evaluation:** compare a persistence baseline, Linear Regression, and Random Forest Regression.
7. **Deployment:** serve predictions using FastAPI.
8. **Dashboard:** submit input features, view predicted speed and congestion category, and inspect recent predictions.

### Input features

The prediction model uses these 12 features:

| Feature           | Meaning                                |
| ----------------- | -------------------------------------- |
| `speed`           | Current traffic speed                  |
| `speed_lag_1`     | Speed 5 minutes earlier                |
| `speed_lag_2`     | Speed 10 minutes earlier               |
| `speed_lag_3`     | Speed 15 minutes earlier               |
| `speed_lag_6`     | Speed 30 minutes earlier               |
| `speed_lag_12`    | Speed 60 minutes earlier               |
| `rolling_mean_3`  | Mean speed over the latest 3 readings  |
| `rolling_mean_6`  | Mean speed over the latest 6 readings  |
| `rolling_mean_12` | Mean speed over the latest 12 readings |
| `hour`            | Hour of day (0–23)                     |
| `day_of_week`     | Day of week (0–6)                      |
| `is_weekend`      | Weekend indicator (0 or 1)             |

**Prediction target:** traffic speed 15 minutes ahead (`target_15min`).

## Model results

The following metrics were recorded during the model evaluation:

| Model                    |                                 MAE (mph) |                                RMSE (mph) |
| ------------------------ | ----------------------------------------: | ----------------------------------------: |
| Persistence baseline     |                                    1.9165 |                                    3.5447 |
| Linear Regression        |                                **1.5880** |                                **2.9295** |
| Random Forest Regression | See `data/processed/model_comparison.csv` | See `data/processed/model_comparison.csv` |

Linear Regression improved MAE by approximately **17.14%** compared with the persistence baseline. Confirm the final Random Forest metrics from the saved model-comparison report before publishing or presenting the results.

- **MAE** measures the average absolute difference between predicted and actual speeds.
- **RMSE** penalizes larger prediction errors more strongly than MAE.

The test set contains 6,186 samples. The split was chronological:

- Training: 24,740 samples.
- Testing: 6,186 samples.

## Backend API

The FastAPI application provides these prediction endpoints:

- `POST /predict` — returns the predicted traffic speed.
- `POST /classify` — returns the congestion category and classification thresholds.

The dashboard sends the 12 input features to both endpoints.

### Example request body

```json
{
  "speed": 68.5,
  "speed_lag_1": 68.2,
  "speed_lag_2": 68.0,
  "speed_lag_3": 67.8,
  "speed_lag_6": 67.5,
  "speed_lag_12": 67.0,
  "rolling_mean_3": 68.1,
  "rolling_mean_6": 67.9,
  "rolling_mean_12": 67.6,
  "hour": 17,
  "day_of_week": 2,
  "is_weekend": 0
}
```

## Dashboard features

- Form for entering the 12 model input features.
- Predicted speed for the next 15 minutes.
- Predicted congestion category.
- Display of the classification thresholds returned by the API.
- Speed-trend chart.
- Recent prediction history (up to the latest 10 predictions).
- Browser-local history persistence and a Clear History control.

**Important limitation:** the dashboard uses manually entered values. It does not currently receive live traffic sensor data. Predictions are estimates based on the trained historical-data model.

## Run locally

These instructions assume the FastAPI application object is named `app` in `api.py`. If your file or application variable has a different name, adjust the Uvicorn target accordingly.

1. Clone or download this repository.
2. Open a terminal in the project root.
3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\Scripts\activate
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

4. Install the project's dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the API:

   ```bash
   uvicorn api:app --reload
   ```

6. Open the dashboard route configured by the FastAPI application. If the app exposes the dashboard at `/dashboard`, visit:

   `http://127.0.0.1:8000/dashboard`

7. FastAPI's interactive API documentation is usually available at:

   `http://127.0.0.1:8000/docs`

## Repository structure

The paths below reflect the project files and data artifacts established during development. Add or adjust entries to match the final repository before publishing.

```text
Traffic-Congestion-Prediction/
├── api.py
├── static/
│   └── index.html
├── data/
│   └── processed/
│       ├── METR-LA-cleaned.csv
│       ├── missing_data_report.csv
│       ├── target_sensor_767523.csv
│       └── model_comparison.csv
├── src/
│   ├── create_features.py
│   └── ...
├── models/
├── requirements.txt
└── README.md
```

## Future improvements

- Connect the application to a live traffic-data source.
- Support predictions for multiple sensors.
- Add automated model retraining and monitoring.
- Evaluate additional models and tuning strategies.
- Add automated tests for the API and dashboard.
- Improve deployment and production configuration.

## Disclaimer

This is an educational machine-learning project. Predictions are estimates and should not be treated as authoritative real-time traffic information.
