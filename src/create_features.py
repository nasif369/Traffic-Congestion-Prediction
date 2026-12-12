import pandas as pd

# Load target sensor dataset
file_path = "data/processed/target_sensor_767523.csv"
df = pd.read_csv(file_path)

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Set timestamp as index
df = df.set_index("timestamp")

# Create lag features
df["speed_lag_1"] = df["speed"].shift(1)
df["speed_lag_2"] = df["speed"].shift(2)
df["speed_lag_3"] = df["speed"].shift(3)
df["speed_lag_6"] = df["speed"].shift(6)
df["speed_lag_12"] = df["speed"].shift(12)

# Create rolling mean features using only past readings
past_speed = df["speed"].shift(1)

df["rolling_mean_3"] = past_speed.rolling(3, min_periods=3).mean()
df["rolling_mean_6"] = past_speed.rolling(6, min_periods=6).mean()
df["rolling_mean_12"] = past_speed.rolling(12, min_periods=12).mean()

# Create time features
df["hour"] = df.index.hour
df["day_of_week"] = df.index.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Create target: speed 15 minutes into the future
df["target_15min"] = df["speed"].shift(-3)

# Remove rows with missing feature or target values
feature_df = df.dropna().copy()

# Define model input and target columns
feature_columns = [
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

target_column = "target_15min"

# Display summary
print("FEATURE ENGINEERING SUMMARY")
print("--------------------------")
print("Original rows:", len(df))
print("Rows after removing missing values:", len(feature_df))
print("Rows removed:", len(df) - len(feature_df))
print("Number of model input features:", len(feature_columns))
print("Target column:", target_column)

print("\nFEATURE DATASET SHAPE:")
print(feature_df.shape)

print("\nFIRST 5 ROWS:")
print(feature_df.head().to_string())

print("\nMODEL INPUT FEATURES:")
print(feature_columns)

# Save feature dataset
output_path = "data/processed/traffic_features.csv"
feature_df.to_csv(output_path)

print("\nFEATURE DATA SAVED TO:", output_path)
