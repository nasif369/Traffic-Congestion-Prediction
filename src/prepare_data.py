import pandas as pd

# Load the cleaned dataset
file_path = "data/processed/METR-LA-cleaned.csv"
df = pd.read_csv(file_path)

# Separate timestamps from sensor readings
sensor_data = df.drop(columns=["timestamp"])

# Calculate missing readings for each sensor
missing_count = sensor_data.isna().sum()
missing_percentage = (missing_count / len(sensor_data)) * 100
valid_count = sensor_data.notna().sum()

# Create a report
missing_report = pd.DataFrame({
    "sensor": sensor_data.columns,
    "missing_count": missing_count.values,
    "missing_percentage": missing_percentage.values,
    "valid_readings": valid_count.values
})

# Sort sensors by missing percentage
missing_report = missing_report.sort_values(
    by="missing_percentage",
    ascending=False
)

# Display results
print("TOP 10 SENSORS WITH MOST MISSING DATA:")
print(missing_report.head(10).to_string(index=False))

print("\nMISSING DATA SUMMARY:")
print("Total sensors:", len(missing_report))
print("Sensors with missing data:",
      (missing_report["missing_count"] > 0).sum())
print("Sensors with no missing data:",
      (missing_report["missing_count"] == 0).sum())
print("Average missing percentage:", round(
    missing_report["missing_percentage"].mean(), 2), "%")
print("Highest missing percentage:", round(
    missing_report["missing_percentage"].max(), 2), "%")

# Save report
output_path = "data/processed/missing_data_report.csv"
missing_report.to_csv(output_path, index=False)

print("\nREPORT SAVED TO:", output_path)
