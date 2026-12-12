
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. LOAD TRAINING AND TEST DATA
# --------------------------------------------------

X_train = pd.read_csv("data/processed/X_train.csv", index_col="timestamp")
X_test = pd.read_csv("data/processed/X_test.csv", index_col="timestamp")

y_train = pd.read_csv("data/processed/y_train.csv",
                      index_col="timestamp").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv",
                     index_col="timestamp").squeeze()

print("DATA LOADED SUCCESSFULLY")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 2. CREATE AND TRAIN LINEAR REGRESSION MODEL
# --------------------------------------------------

model = LinearRegression()

# Learn patterns from training data
model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")


# --------------------------------------------------
# 3. MAKE PREDICTIONS ON TEST DATA
# --------------------------------------------------

linear_predictions = model.predict(X_test)

# Persistence baseline predictions:
# Assume future speed equals the current speed
baseline_predictions = X_test["speed"].values


# --------------------------------------------------
# 4. EVALUATE BOTH MODELS
# --------------------------------------------------

linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = mean_squared_error(y_test, linear_predictions) ** 0.5

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = mean_squared_error(y_test, baseline_predictions) ** 0.5

print("\nMODEL EVALUATION")
print("----------------------------------------")
print("Linear Regression:")
print("MAE:", round(linear_mae, 4), "km/h")
print("RMSE:", round(linear_rmse, 4), "km/h")

print("\nPersistence Baseline:")
print("MAE:", round(baseline_mae, 4), "km/h")
print("RMSE:", round(baseline_rmse, 4), "km/h")


# --------------------------------------------------
# 5. CALCULATE IMPROVEMENT OVER BASELINE
# --------------------------------------------------

mae_improvement = (
    (baseline_mae - linear_mae) / baseline_mae
) * 100

print("\nCOMPARISON")
print("----------------------------------------")

if linear_mae < baseline_mae:
    print(f"Linear Regression improved MAE by {mae_improvement:.2f}%")
elif linear_mae > baseline_mae:
    print(f"Linear Regression MAE is worse by {abs(mae_improvement):.2f}%")
else:
    print("Both models have the same MAE.")


# --------------------------------------------------
# 6. CREATE PREDICTION RESULTS TABLE
# --------------------------------------------------

results = pd.DataFrame(
    {
        "current_speed": X_test["speed"],
        "actual_speed_15min": y_test,
        "linear_prediction": linear_predictions,
        "linear_abs_error": abs(y_test - linear_predictions),
        "baseline_prediction": baseline_predictions,
        "baseline_abs_error": abs(y_test - baseline_predictions),
    },
    index=X_test.index
)

print("\nFIRST 10 PREDICTIONS")
print("----------------------------------------")
print(results.head(10).round(4))


# --------------------------------------------------
# 7. SAVE PREDICTIONS
# --------------------------------------------------

output_path = "data/processed/linear_regression_predictions.csv"

results.to_csv(output_path)

print("\nPredictions saved successfully to:", output_path)


# --------------------------------------------------
# 8. SAVE MODEL PERFORMANCE SUMMARY
# --------------------------------------------------

summary = pd.DataFrame(
    {
        "model": ["Persistence Baseline", "Linear Regression"],
        "MAE": [baseline_mae, linear_mae],
        "RMSE": [baseline_rmse, linear_rmse],
    }
)

summary.to_csv("data/processed/model_comparison.csv", index=False)

print("\nMODEL COMPARISON SUMMARY")
print("----------------------------------------")
print(summary.round(4).to_string(index=False))

print("\nModel comparison saved to:")
print("data/processed/model_comparison.csv")
