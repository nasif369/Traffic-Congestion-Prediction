
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

print("=" * 50)
print("SAVING TUNED RANDOM FOREST MODEL")
print("=" * 50)

# Load training files
X_train = pd.read_csv("data/processed/X_train.csv")
y_train_df = pd.read_csv("data/processed/y_train.csv")

# Select the 12 input features
features = [
    "speed",
    "speed_lag_1",
    "speed_lag_2",
    "speed_lag_3",
    "speed_lag_6",
    "speed_lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "hour",
    "day_of_week",
    "is_weekend"
]

X_train = X_train[features]

# Select only the value we want to predict
y_train = y_train_df["target_15min"]

print("\nTraining data loaded.")
print(f"Training samples: {len(X_train)}")
print(f"Input features: {len(X_train.columns)}")
print(f"Target values: {len(y_train)}")

# Create tuned Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=4,
    max_features=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Train
print("\nTraining the tuned model...")
model.fit(X_train, y_train)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
model_path = "models/tuned_random_forest.pkl"
joblib.dump(model, model_path)

print("\n" + "=" * 50)
print("MODEL SAVED SUCCESSFULLY!")
print("=" * 50)
print(f"Location: {model_path}")
