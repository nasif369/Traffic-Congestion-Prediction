
import os
import joblib
import pandas as pd

from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("RANDOM FOREST CONGESTION CLASSIFIER")
print("=" * 55)

# 1. Define the 12 input features
features = [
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

# 2. Load training and testing data
print("\nLoading datasets...")

X_train = pd.read_csv("data/processed/X_train.csv")[features]
X_test = pd.read_csv("data/processed/X_test.csv")[features]

y_train = pd.read_csv(
    "data/processed/y_train_classes.csv"
)["congestion_class"]

y_test = pd.read_csv(
    "data/processed/y_test_classes.csv"
)["congestion_class"]

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Input features: {len(features)}")

# 3. Create classifier
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    warm_start=True
)

# 4. Train in batches so tqdm shows real training progress
print("\nTraining Random Forest Classifier...")

batch_size = 10
total_trees = 200

for trees in tqdm(
    range(batch_size, total_trees + 1, batch_size),
    desc="Training trees",
    unit="batch"
):
    model.set_params(n_estimators=trees)
    model.fit(X_train, y_train)

print("\nTraining completed!")

# 5. Make predictions
print("\nEvaluating model...")

y_pred = model.predict(X_test)

# 6. Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
balanced_accuracy = balanced_accuracy_score(y_test, y_pred)

print("\n" + "=" * 55)
print("CLASSIFICATION RESULTS")
print("=" * 55)

print(f"\nAccuracy: {accuracy * 100:.2f}%")
print(f"Balanced Accuracy: {balanced_accuracy * 100:.2f}%")

print("\nDetailed Classification Report:")

report = classification_report(
    y_test,
    y_pred,
    labels=[
        "High Congestion",
        "Moderate Congestion",
        "Low Congestion"
    ],
    zero_division=0
)

print(report)

# 7. Confusion matrix
labels = [
    "High Congestion",
    "Moderate Congestion",
    "Low Congestion"
]

cm = confusion_matrix(y_test, y_pred, labels=labels)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

print("\nConfusion Matrix:")
print(cm_df)

# 8. Save model and results
os.makedirs("models", exist_ok=True)

os.makedirs("data/processed", exist_ok=True)

joblib.dump(
    model,
    "models/congestion_classifier.pkl"
)

cm_df.to_csv(
    "data/processed/congestion_confusion_matrix.csv"
)

pd.DataFrame({
    "actual": y_test,
    "predicted": y_pred
}).to_csv(
    "data/processed/congestion_predictions.csv",
    index=False
)

print("\n" + "=" * 55)
print("CLASSIFIER SAVED SUCCESSFULLY!")
print("=" * 55)

print("Model: models/congestion_classifier.pkl")
print("Confusion matrix: data/processed/congestion_confusion_matrix.csv")
print("Predictions: data/processed/congestion_predictions.csv")
