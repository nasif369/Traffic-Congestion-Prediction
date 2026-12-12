
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 50)
print("RANDOM FOREST REGRESSION")
print("=" * 50)

# 1. Load training and testing data
X_train = pd.read_csv(
    "data/processed/X_train.csv",
    index_col="timestamp"
)

X_test = pd.read_csv(
    "data/processed/X_test.csv",
    index_col="timestamp"
)

y_train = pd.read_csv(
    "data/processed/y_train.csv",
    index_col="timestamp"
).squeeze()

y_test = pd.read_csv(
    "data/processed/y_test.csv",
    index_col="timestamp"
).squeeze()

print("\nDATA LOADED SUCCESSFULLY")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 2. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# 3. Train the model
print("\nTRAINING RANDOM FOREST MODEL...")
model.fit(X_train, y_train)

print("\nRANDOM FOREST MODEL TRAINED SUCCESSFULLY")

# 4. Predict future traffic speeds
print("\nGENERATING PREDICTIONS...")
rf_predictions = model.predict(X_test)

# 5. Calculate evaluation metrics
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = mean_squared_error(y_test, rf_predictions) ** 0.5

baseline_predictions = X_test["speed"].values
baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = mean_squared_error(y_test, baseline_predictions) ** 0.5

# Load previous Linear Regression predictions
linear_results = pd.read_csv(
    "data/processed/linear_regression_predictions.csv",
    index_col="timestamp"
)

linear_predictions = linear_results["linear_prediction"].values

linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = mean_squared_error(y_test, linear_predictions) ** 0.5

# 6. Display evaluation results
print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print("\nRandom Forest:")
print("MAE:", round(rf_mae, 4), "km/h")
print("RMSE:", round(rf_rmse, 4), "km/h")

print("\nLinear Regression:")
print("MAE:", round(linear_mae, 4), "km/h")
print("RMSE:", round(linear_rmse, 4), "km/h")

print("\nPersistence Baseline:")
print("MAE:", round(baseline_mae, 4), "km/h")
print("RMSE:", round(baseline_rmse, 4), "km/h")

# 7. Compare all three models
summary = pd.DataFrame({
    "model": [
        "Persistence Baseline",
        "Linear Regression",
        "Random Forest"
    ],
    "MAE": [
        baseline_mae,
        linear_mae,
        rf_mae
    ],
    "RMSE": [
        baseline_rmse,
        linear_rmse,
        rf_rmse
    ]
})

print("\n" + "=" * 50)
print("FINAL MODEL COMPARISON")
print("=" * 50)
print(summary.round(4).to_string(index=False))

best_model = summary.loc[summary["MAE"].idxmin(), "model"]
print("\nBEST MODEL BASED ON MAE:", best_model)

# 8. Calculate improvement over baseline
improvement = (
    (baseline_mae - rf_mae) / baseline_mae
) * 100

print("\nRandom Forest MAE improvement over baseline:",
      round(improvement, 2), "%")

# 9. Save predictions
results = pd.DataFrame({
    "current_speed": X_test["speed"],
    "actual_speed_15min": y_test,
    "random_forest_prediction": rf_predictions,
    "random_forest_abs_error": abs(y_test - rf_predictions)
}, index=X_test.index)

output_path = "data/processed/random_forest_predictions.csv"
results.to_csv(output_path)

print("\nPredictions saved to:", output_path)

# 10. Save model comparison
summary.to_csv(
    "data/processed/model_comparison.csv",
    index=False
)

print("Model comparison saved to:")
print("data/processed/model_comparison.csv")

print("\nFIRST 10 RANDOM FOREST PREDICTIONS")
print(results.head(10).round(4))

print("\n" + "=" * 50)
print("RANDOM FOREST EXPERIMENT COMPLETED!")
print("=" * 50)
