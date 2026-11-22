import json
import os
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("data/processed/test.csv")

FEATURES = ["temp_mean_15", "vib_std_5", "rpm_change_10", "machine_id"]
TARGET = "overheat_10"

X = df[FEATURES]
y = df[TARGET]

model = mlflow.sklearn.load_model(
    "models/champion",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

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
