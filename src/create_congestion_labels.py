
import pandas as pd
from tqdm import tqdm

print("=" * 55)
print("CREATING TRAFFIC CONGESTION LABELS")
print("=" * 55)

# Load target files
train = pd.read_csv("data/processed/y_train.csv")
test = pd.read_csv("data/processed/y_test.csv")

target = "target_15min"

# Calculate thresholds using TRAINING data only
high_threshold = train[target].quantile(0.20)
moderate_threshold = train[target].quantile(0.50)

print("\nCategory thresholds:")
print(f"High congestion: <= {high_threshold:.2f} mph")
print(f"Moderate congestion: <= {moderate_threshold:.2f} mph")
print("Low congestion: above moderate threshold")


def create_labels(data):
    labels = []

    chunk_size = 1000

    for start in tqdm(
        range(0, len(data), chunk_size),
        desc="Creating labels",
        unit="chunk"
    ):
        chunk = data[target].iloc[start:start + chunk_size]

        for speed in chunk:
            if speed <= high_threshold:
                labels.append("High Congestion")
            elif speed <= moderate_threshold:
                labels.append("Moderate Congestion")
            else:
                labels.append("Low Congestion")

    return labels


# Create labels
train["congestion_class"] = create_labels(train)
test["congestion_class"] = create_labels(test)

# Save labeled datasets
train.to_csv(
    "data/processed/y_train_classes.csv",
    index=False
)

test.to_csv(
    "data/processed/y_test_classes.csv",
    index=False
)

# Display training distribution
print("\n" + "=" * 55)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 55)

counts = train["congestion_class"].value_counts()

for category in [
    "High Congestion",
    "Moderate Congestion",
    "Low Congestion"
]:
    count = counts.get(category, 0)
    percentage = count / len(train) * 100

    print(f"\n{category}:")
    print(f"Samples: {count}")
    print(f"Percentage: {percentage:.2f}%")

print("\n" + "=" * 55)
print("LABEL CREATION COMPLETED!")
print("=" * 55)
print("Saved:")
print("data/processed/y_train_classes.csv")
print("data/processed/y_test_classes.csv")
