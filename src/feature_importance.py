
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

print("=" * 50)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 50)

# 1. Load training data
X_train = pd.read_csv(
    "data/processed/X_train.csv",
    index_col="timestamp"
)

y_train = pd.read_csv(
    "data/processed/y_train.csv",
    index_col="timestamp"
).squeeze()

print("\nDATA LOADED SUCCESSFULLY")
print("Training samples:", len(X_train))
print("Number of features:", len(X_train.columns))

# 2. Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nTRAINING RANDOM FOREST...")
model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")

# 3. Extract feature importance
importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

# 4. Display results
print("\n" + "=" * 50)
print("FEATURE IMPORTANCE RANKING")
print("=" * 50)

print(importance.to_string(
    index=False,
    formatters={"importance": "{:.4f}".format}
))

# 5. Save feature importance
os.makedirs("data/processed", exist_ok=True)

csv_path = "data/processed/random_forest_feature_importance.csv"
importance.to_csv(csv_path, index=False)

print("\nFeature importance saved to:", csv_path)

# 6. Create a bar chart
plt.figure(figsize=(10, 7))

plt.barh(
    importance["feature"],
    importance["importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

image_path = "data/processed/random_forest_feature_importance.png"
plt.savefig(image_path, dpi=300)

print("Feature importance chart saved to:", image_path)

plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
