
import pandas as pd
import numpy as np

# Load testing features and actual future speed
X_test = pd.read_csv(
    "data/processed/X_test.csv",
    index_col="timestamp"
)

y_test = pd.read_csv(
    "data/processed/y_test.csv",
    index_col="timestamp"
).squeeze()

# Baseline prediction:
# Assume speed 15 minutes later equals current speed
y_pred_baseline = X_test["speed"]

# Calculate errors
errors = y_test - y_pred_baseline

# Calculate evaluation metrics
mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors ** 2))

# Display results
print("PERSISTENCE BASELINE EVALUATION")
print("--------------------------------")
print("Testing samples:", len(y_test))
print("MAE:", round(mae, 4), "km/h")
print("RMSE:", round(rmse, 4), "km/h")

# Create a comparison table
comparison = pd.DataFrame({
    "current_speed": X_test["speed"],
    "actual_speed_15min": y_test,
    "baseline_prediction": y_pred_baseline,
    "error": errors,
    "absolute_error": np.abs(errors)
})

# Display first 10 predictions
print("\nFIRST 10 PREDICTIONS")
print("--------------------")
print(comparison.head(10))

# Save prediction results
comparison.to_csv(
    "data/processed/baseline_predictions.csv"
)

print("\nBaseline predictions saved successfully.")
