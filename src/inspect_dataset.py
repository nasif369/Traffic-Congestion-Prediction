import pandas as pd

file_path = "data/raw/METR-LA.csv"

df = pd.read_csv(file_path)

print("FIRST 5 ROWS:")
print(df.head())

print("\nSHAPE:")
print(df.shape)

print("\nFIRST 10 COLUMN NAMES:")
print(df.columns[:10])

print("\nDATA TYPES:")
print(df.dtypes.head(10))

print("\nMISSING VALUES:")
print(df.isnull().sum().sum())
# ........
# Count zero values in sensor columns
sensor_data = df.iloc[:, 1:]

zero_count = (sensor_data == 0).sum().sum()

total_values = sensor_data.size

zero_percentage = (zero_count / total_values) * 100

print("\nZERO VALUE ANALYSIS:")
print("Total sensor readings:", total_values)
print("Zero readings:", zero_count)
print("Zero percentage:", round(zero_percentage, 2), "%")
# ...
# Zero readings per sensor
zero_per_sensor = (sensor_data == 0).sum()

print("\nTOP 10 SENSORS WITH MOST ZERO READINGS:")
print(zero_per_sensor.sort_values(ascending=False).head(10))
##
# Zero readings per timestamp
zero_per_timestamp = (sensor_data == 0).sum(axis=1)

print("\nTOP 10 TIMESTAMPS WITH MOST ZERO READINGS:")
print(zero_per_timestamp.sort_values(ascending=False).head(10))
##
# Find timestamps where all sensors recorded zero
all_zero_rows = (sensor_data == 0).all(axis=1)

print("\nROWS WHERE ALL SENSORS ARE ZERO:")
print("Total all-zero timestamps:", all_zero_rows.sum())

print("\nFIRST 15 ALL-ZERO TIMESTAMPS:")
print(df.loc[all_zero_rows, "Unnamed: 0"].head(15))
##
# Group consecutive all-zero timestamps into blocks
all_zero_times = pd.to_datetime(df.loc[all_zero_rows, "Unnamed: 0"])

block_ids = (
    all_zero_times.diff()
    .ne(pd.Timedelta(minutes=5))
    .cumsum()
)

zero_blocks = all_zero_times.groupby(block_ids).agg(
    start="min",
    end="max",
    count="size"
)

zero_blocks["duration_minutes"] = zero_blocks["count"] * 5

print("\nTOP 10 LONGEST ALL-ZERO BLOCKS:")
print(zero_blocks.sort_values("count", ascending=False).head(10))
# Display complete details of the 3 longest all-zero blocks
longest_blocks = zero_blocks.sort_values(
    "count", ascending=False
).head(3)

print("\nFULL DETAILS OF TOP 3 ZERO BLOCKS:")
print(longest_blocks.to_string(index=False))
