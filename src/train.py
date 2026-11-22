import os
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import ParameterGrid

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

EXPERIMENT = "oppe1-overheat"
MODEL_NAME = "overheat-predictor"

os.makedirs("mlflow-artifacts", exist_ok=True)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(EXPERIMENT)


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    features = ["temp_mean_15", "vib_std_5", "rpm_change_10", "machine_id"]
    target = "overheat_10"

    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    preprocessor = ColumnTransformer(
        transformers=[
            ("machine", OneHotEncoder(handle_unknown="ignore"), ["machine_id"]),
            ("numeric", "passthrough", ["temp_mean_15", "vib_std_5", "rpm_change_10"]),
        ]
    )

    grid = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10],
        "class_weight": ["balanced"],
    }

    best_f1 = -1
    best_model = None

    for params in ParameterGrid(grid):
        with mlflow.start_run() as run:
            model = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(
                    random_state=42, **params
                )),
            ])

            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            precision = precision_score(y_test, pred, pos_label=1, zero_division=0)
            recall = recall_score(y_test, pred, pos_label=1, zero_division=0)
            f1 = f1_score(y_test, pred, pos_label=1, zero_division=0)

            mlflow.set_tag("iteration", "2")
            mlflow.log_params(params)
            mlflow.log_metrics({
                "precision_class1": precision,
                "recall_class1": recall,
                "f1_class1": f1,
            })

            mlflow.sklearn.log_model(model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"])

            print(params, "Precision:", precision, "Recall:", recall, "F1:", f1)

            if f1 > best_f1:
                best_f1 = f1
                best_model = model

    # Register the best model
    with mlflow.start_run(run_name="best_model_registration"):
        mlflow.sklearn.log_model(
            best_model,
            "best_model", skops_trusted_types=["sklearn.tree._tree.Tree"],
            registered_model_name=MODEL_NAME,
        )

    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if versions:
        latest = max(versions, key=lambda v: int(v.version))
        client.set_registered_model_alias(MODEL_NAME, "champion", latest.version)

    print("Best F1 class 1:", best_f1)
    print("Registered:", MODEL_NAME, "alias champion")


if __name__ == "__main__":
    main()
