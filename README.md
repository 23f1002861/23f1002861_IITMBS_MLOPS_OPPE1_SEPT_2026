
# Machine Overheat Prediction — MLOps OPPE-1

## 1. Project Overview

This project develops an end-to-end MLOps pipeline for predicting machine overheating using sensor data.

The objective is to predict whether a machine is likely to overheat based on sensor-derived features. The project demonstrates data versioning, feature engineering, model training, evaluation, experiment tracking, feature-store management, cloud storage and CI automation.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- MLflow
- DVC
- Google Cloud Storage (GCS)
- Feast
- Git and GitHub
- GitHub Actions
- Pytest

## 3. Project Workflow

The project follows the workflow below:

1. Collect and version raw sensor datasets.
2. Clean and combine datasets from different iterations.
3. Perform feature engineering.
4. Prepare training and testing datasets.
5. Train and evaluate machine-learning models.
6. Track experiments using MLflow.
7. Register the trained model and assign the champion alias.
8. Store data and model artifacts in Google Cloud Storage.
9. Manage features using Feast.
10. Automate evaluation and testing through GitHub Actions.

## 4. Data Versioning

DVC is used to version the datasets and store data artifacts in Google Cloud Storage.

### Raw datasets

- `machines_v0.csv`
- `machines_v1.csv`

### Processed datasets

- `iteration1.csv`
- `iteration2_all.csv`
- `train.csv`
- `test.csv`

The datasets are tracked using DVC, while the actual data files are stored in the configured Google Cloud Storage remote.

## 5. Feature Engineering

The following features are created from sensor data:

| Feature | Description |
|---|---|
| `temp_mean_15` | Rolling mean of temperature over 15 observations |
| `vib_std_5` | Rolling standard deviation of vibration over 5 observations |
| `rpm_change_10` | RPM change over 10 observations |
| `overheat_10` | Target variable for overheating prediction |

Feature engineering logic is implemented in:

`src/features.py`

## 6. Data Preparation

Data preparation and processing scripts are located in:

`src/prepare_data.py`

The processed dataset is divided into training and testing datasets to evaluate the model's performance on unseen data.

## 7. Model Training

The model training pipeline is implemented in:

`src/train.py`

A Random Forest classifier was used for overheating prediction.

The selected model configuration was:

- `class_weight`: balanced
- `max_depth`: 10
- `n_estimators`: 50

## 8. Model Evaluation

The model is evaluated using:

- Precision
- Recall
- F1-score
- Confusion matrix

### Evaluation results

| Metric | Value |
|---|---:|
| Precision | 0.5090 |
| Recall | 0.9316 |
| F1-score | 0.6583 |

### Confusion Matrix

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 17,317 | 1,116 |
| Actual Positive | 85 | 1,157 |

The model achieves high recall, which is important for identifying overheating events and reducing the number of missed overheating cases.

Evaluation scripts:

- `src/evaluate.py`
- `src/evaluate_ci.py`

## 9. MLflow Experiment Tracking

MLflow is used for experiment tracking and model registry management.

Experiment:

`oppe1-overheat`

Registered model:

`overheat-predictor`

Champion alias:

`champion`

Model version:

`1`

MLflow tracks experiment runs, model parameters, evaluation metrics and registered model versions.

## 10. Feature Store — Feast

Feast is used to organize and manage machine sensor features.

### Feast project

`overheat_project`

### Entity

`machine`

### Feature View

`machine_sensor_features`

### Features

- `temp_mean_15`
- `vib_std_5`
- `rpm_change_10`

### Feature Service

`overheat_model_v1`

The Feast configuration and feature definitions are located in:

`feature_store/feature_repo/feature_repo/`

## 11. Model Artifact Storage

The champion model is stored in Google Cloud Storage.

GCS location:

`gs://23f1002861_oppe1/models/champion/`

The model artifacts include:

- `MLmodel`
- `model.skops`
- `conda.yaml`
- `python_env.yaml`
- `requirements.txt`

## 12. Continuous Integration

GitHub Actions is used to automate model evaluation and testing.

The CI workflow is located at:

`.github/workflows/ci.yml`

### CI workflow steps

1. Authenticate with Google Cloud using Workload Identity Federation.
2. Set up the required Python environment.
3. Install project dependencies.
4. Pull the test dataset using DVC.
5. Download the champion model from Google Cloud Storage.
6. Evaluate the model using the CI evaluation script.
7. Run automated tests using Pytest.
8. Generate a GitHub Actions summary.
9. Post evaluation results to the pull request.

The CI workflow helps validate the project automatically whenever changes are submitted through a pull request.

## 13. Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   ├── raw/
│   └── processed/
├── feature_store/
│   └── feature_repo/
├── models/
├── reports/
├── src/
│   ├── features.py
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── evaluate_ci.py
├── tests/
│   └── test_features.py
├── requirements.txt
├── README.md
└── .gitignore
