
import pandas as pd

# Load training target
data = pd.read_csv("data/processed/y_train.csv")

speeds = data["target_15min"]

print("=" * 50)
print("TRAFFIC SPEED DISTRIBUTION")
print("=" * 50)

print(f"\nMinimum speed: {speeds.min():.2f} mph")
print(f"Maximum speed: {speeds.max():.2f} mph")
print(f"Average speed: {speeds.mean():.2f} mph")

print("\nSpeed percentiles:")
print(speeds.quantile([0.25, 0.50, 0.75, 0.90]))

print("\nDistribution check completed.")
