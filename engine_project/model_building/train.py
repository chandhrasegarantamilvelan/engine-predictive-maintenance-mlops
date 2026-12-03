"""
Model training script with experiment tracking (Rubric 4 - Model Building).

Loads the train/test splits, builds an imputation + Random Forest pipeline,
tunes it with GridSearchCV, logs the tuned parameters and evaluation metrics to
MLflow, and saves the best pipeline into the deployment folder so the workflow
can commit it back to the repo.
"""

import os
import joblib
import pandas as pd
import mlflow

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

DEPLOY_DIR = os.path.join("engine_project", "deployment")
MODEL_PATH = os.path.join(DEPLOY_DIR, "best_engine_model_v1.joblib")

FEATURES = [
    "engine_rpm", "lub_oil_pressure", "fuel_pressure",
    "coolant_pressure", "lub_oil_temp", "coolant_temp",
]


def main():
    Xtrain = pd.read_csv("Xtrain.csv")
    Xtest = pd.read_csv("Xtest.csv")
    ytrain = pd.read_csv("ytrain.csv").squeeze("columns")
    ytest = pd.read_csv("ytest.csv").squeeze("columns")

    # median imputation (safety net) + Random Forest; class_weight handles the
    # mild imbalance. No scaler/encoder: all features numeric, RF scale-invariant.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=42)),
    ])

    # Trees are bounded on purpose so the serialized model stays small (well
    # under GitHub's 100 MB file limit) without hurting metrics - the sensor
    # signal is weak (all |corr| < 0.2), so deep, unbounded trees only memorise
    # noise and bloat the .joblib. Bounded max_depth + higher min_samples_leaf
    # keep the forest compact.
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [6, 10, 14],
        "model__min_samples_leaf": [20, 50],
        "model__max_features": ["sqrt"],
    }

    grid = GridSearchCV(pipe, param_grid, cv=5, scoring="f1", n_jobs=-1)

    mlflow.set_experiment("engine-predictive-maintenance")
    with mlflow.start_run():
        grid.fit(Xtrain[FEATURES], ytrain)
        best = grid.best_estimator_

        preds = best.predict(Xtest[FEATURES])
        metrics = {
            "accuracy": accuracy_score(ytest, preds),
            "precision": precision_score(ytest, preds),
            "recall": recall_score(ytest, preds),
            "f1": f1_score(ytest, preds),
            "cv_best_f1": grid.best_score_,
        }

        mlflow.log_params(grid.best_params_)
        mlflow.log_metrics(metrics)

        cm = confusion_matrix(ytest, preds)
        print("Best parameters:", grid.best_params_)
        print("\nTest metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        print("\nConfusion matrix [rows=actual, cols=predicted]:")
        print(cm)
        print("\nClassification report:\n", classification_report(ytest, preds))

        os.makedirs(DEPLOY_DIR, exist_ok=True)
        joblib.dump(best, MODEL_PATH)
        print("Saved best model to", MODEL_PATH)


if __name__ == "__main__":
    main()
