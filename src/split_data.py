import pandas as pd

# Load engineered dataset
file_path = "data/processed/traffic_features.csv"
df = pd.read_csv(file_path, index_col="timestamp")

# Convert index to datetime
df.index = pd.to_datetime(df.index)

# Sort chronologically to ensure correct time order
df = df.sort_index()

# Define model features (X) and target (y)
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

X = df[feature_columns]
y = df[target_column]

# Calculate split point (80% training, 20% testing)
split_index = int(len(df) * 0.8)

# Split chronologically without shuffling
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Display split summary
print("TRAIN / TEST SPLIT SUMMARY")
print("--------------------------")
print("Total rows:", len(df))
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("\nTRAINING PERIOD:")
print("Start:", X_train.index.min())
print("End:", X_train.index.max())

print("\nTESTING PERIOD:")
print("Start:", X_test.index.min())
print("End:", X_test.index.max())

print("\nFEATURE SHAPES:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Save split datasets
X_train.to_csv("data/processed/X_train.csv")
X_test.to_csv("data/processed/X_test.csv")
y_train.to_csv("data/processed/y_train.csv")
y_test.to_csv("data/processed/y_test.csv")

print("\nSPLIT DATA SAVED SUCCESSFULLY")
