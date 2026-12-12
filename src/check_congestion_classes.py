
import pandas as pd
from tqdm import tqdm

print("=" * 50)
print("CHECKING CONGESTION CATEGORY DISTRIBUTION")
print("=" * 50)

# Load training target
data = pd.read_csv("data/processed/y_train.csv")
speeds = data["target_15min"]

# Define categories


def classify_speed(speed):
    if speed < 30:
        return "High Congestion"
    elif speed < 50:
        return "Moderate Congestion"
    else:
        return "Low Congestion"


# Process in chunks with progress bar
chunk_size = 1000
categories = []

print("\nClassifying traffic speeds...")

for start in tqdm(range(0, len(speeds), chunk_size),
                  desc="Processing",
                  unit="chunk"):
    chunk = speeds.iloc[start:start + chunk_size]
    categories.extend(chunk.apply(classify_speed))

# Count categories
results = pd.Series(categories).value_counts()

print("\n" + "=" * 50)
print("CONGESTION CATEGORY RESULTS")
print("=" * 50)

for category in [
    "Low Congestion",
    "Moderate Congestion",
    "High Congestion"
]:
    count = results.get(category, 0)
    percentage = (count / len(speeds)) * 100

    print(f"\n{category}")
    print(f"Samples: {count}")
    print(f"Percentage: {percentage:.2f}%")

print("\nTotal samples:", len(speeds))
print("\nCategory checking completed!")
