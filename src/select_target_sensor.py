import pandas as pd
import matplotlib.pyplot as plt

# Load the cleaned dataset
file_path = "data/processed/METR-LA-cleaned.csv"
df = pd.read_csv(file_path)

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Select our target sensor
target_sensor = "767523"

# Extract timestamp and target sensor
target_df = df[["timestamp", target_sensor]].copy()

# Rename sensor column to speed
target_df = target_df.rename(columns={target_sensor: "speed"})

# Display basic information
print("TARGET SENSOR DATA")
print("--------------------------")
print("Sensor ID:", target_sensor)
print("Total timestamps:", len(target_df))
print("Valid readings:", target_df["speed"].notna().sum())
print("Missing readings:", target_df["speed"].isna().sum())
print("Missing percentage:", round(
    target_df["speed"].isna().mean() * 100, 2), "%")

# Display first 5 rows
print("\nFIRST 5 ROWS:")
print(target_df.head())

# Display descriptive statistics
print("\nSPEED STATISTICS:")
print(target_df["speed"].describe())

# Save target sensor dataset
output_path = "data/processed/target_sensor_767523.csv"
target_df.to_csv(output_path, index=False)

print("\nTARGET DATA SAVED TO:", output_path)

# Plot traffic speed over time
plt.figure(figsize=(15, 5))

plt.plot(
    target_df["timestamp"],
    target_df["speed"],
    linewidth=0.5
)

plt.title(f"Traffic Speed Over Time - Sensor {target_sensor}")
plt.xlabel("Timestamp")
plt.ylabel("Speed")
plt.grid(True)
plt.tight_layout()

plt.show()
