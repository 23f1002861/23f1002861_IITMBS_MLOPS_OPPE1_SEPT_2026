import json
import os

import mlflow
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

TEST_PATH = "data/processed/test.csv"
MODEL_URI = "models:/overheat-predictor@champion"

df = pd.read_csv(TEST_PATH)

FEATURES = ["temp_mean_15", "vib_std_5", "rpm_change_10", "machine_id"]
TARGET = "overheat_10"

X = df[FEATURES]
y = df[TARGET]

model = mlflow.sklearn.load_model(MODEL_URI)
predictions = model.predict(X)

precision = precision_score(y, predictions, zero_division=0)
recall = recall_score(y, predictions, zero_division=0)
f1 = f1_score(y, predictions, zero_division=0)
cm = confusion_matrix(y, predictions)

metrics = {
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
}

os.makedirs("reports", exist_ok=True)

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open("reports/confusion_matrix.txt", "w") as f:
    f.write(str(cm))

print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("Confusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y, predictions, zero_division=0))
