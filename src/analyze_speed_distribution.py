
import pandas as pd
from tqdm import tqdm

print("=" * 50)
print("ANALYZING TRAFFIC SPEED DISTRIBUTION")
print("=" * 50)

data = pd.read_csv("data/processed/y_train.csv")
speeds = data["target_15min"]

print("\nCalculating percentiles...")

percentiles = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]

for p in tqdm(percentiles, desc="Analyzing", unit="percentile"):
    value = speeds.quantile(p / 100)
    print(f"{p}th percentile: {value:.2f} mph")

print("\nSpeed histogram ranges:")

bins = [0, 10, 20, 30, 40, 50, 60, 70, 80]

counts = pd.cut(speeds, bins=bins).value_counts().sort_index()

for interval, count in tqdm(
    counts.items(),
    total=len(counts),
    desc="Counting ranges",
    unit="range"
):
    print(f"{interval}: {count} samples")

print("\nAnalysis completed!")
