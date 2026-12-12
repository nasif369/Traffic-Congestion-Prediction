
import os
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 55)
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 55)

# 1. Load datasets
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

# 2. Define hyperparameter combinations
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": [1.0, 0.7]
}

# 3. Use time-series cross-validation
time_cv = TimeSeriesSplit(n_splits=3)

# 4. Create Random Forest
rf = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)

# 5. Configure randomized search
search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=12,
    scoring="neg_mean_absolute_error",
    cv=time_cv,
    verbose=2,
    random_state=42,
    n_jobs=-1,
    refit=True
)

# 6. Run hyperparameter tuning
print("\nSTARTING HYPERPARAMETER SEARCH...")
print("Configurations to test:", 12)
print("Cross-validation folds:", 3)
print("Total model fits: 36")

search.fit(X_train, y_train)

print("\nHYPERPARAMETER SEARCH COMPLETED!")

# 7. Display best configuration
print("\n" + "=" * 55)
print("BEST HYPERPARAMETERS")
print("=" * 55)

print(search.best_params_)

print(
    "\nBest cross-validation MAE:",
    round(-search.best_score_, 4),
    "km/h"
)

# 8. Evaluate tuned model on unseen test data
best_model = search.best_estimator_

print("\nGENERATING TEST PREDICTIONS...")
tuned_predictions = best_model.predict(X_test)

tuned_mae = mean_absolute_error(y_test, tuned_predictions)
tuned_rmse = mean_squared_error(y_test, tuned_predictions) ** 0.5

print("\nTUNED RANDOM FOREST RESULTS")
print("MAE:", round(tuned_mae, 4), "km/h")
print("RMSE:", round(tuned_rmse, 4), "km/h")

# 9. Load previous model results
linear_results = pd.read_csv(
    "data/processed/linear_regression_predictions.csv",
    index_col="timestamp"
)

original_rf_results = pd.read_csv(
    "data/processed/random_forest_predictions.csv",
    index_col="timestamp"
)

linear_predictions = linear_results["linear_prediction"].values
original_rf_predictions = (
    original_rf_results["random_forest_prediction"].values
)
baseline_predictions = X_test["speed"].values

# 10. Compare all models
summary = pd.DataFrame({
    "model": [
        "Persistence Baseline",
        "Linear Regression",
        "Original Random Forest",
        "Tuned Random Forest"
    ],
    "MAE": [
        mean_absolute_error(y_test, baseline_predictions),
        mean_absolute_error(y_test, linear_predictions),
        mean_absolute_error(y_test, original_rf_predictions),
        tuned_mae
    ],
    "RMSE": [
        mean_squared_error(y_test, baseline_predictions) ** 0.5,
        mean_squared_error(y_test, linear_predictions) ** 0.5,
        mean_squared_error(y_test, original_rf_predictions) ** 0.5,
        tuned_rmse
    ]
})

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(summary.round(4).to_string(index=False))

best_name = summary.loc[summary["MAE"].idxmin(), "model"]
print("\nBEST MODEL BASED ON MAE:", best_name)

# 11. Save tuned predictions and results
os.makedirs("data/processed", exist_ok=True)

results = pd.DataFrame({
    "current_speed": X_test["speed"],
    "actual_speed_15min": y_test,
    "tuned_random_forest_prediction": tuned_predictions,
    "absolute_error": abs(y_test - tuned_predictions)
}, index=X_test.index)

results.to_csv(
    "data/processed/tuned_random_forest_predictions.csv"
)

summary.to_csv(
    "data/processed/model_comparison_tuned.csv",
    index=False
)

print("\nFILES SAVED SUCCESSFULLY")
print("data/processed/tuned_random_forest_predictions.csv")
print("data/processed/model_comparison_tuned.csv")

print("\nFIRST 10 TUNED PREDICTIONS")
print(results.head(10).round(4))

print("\n" + "=" * 55)
print("RANDOM FOREST TUNING COMPLETED!")
print("=" * 55)

