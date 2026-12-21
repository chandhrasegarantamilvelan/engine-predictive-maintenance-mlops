"""
Model training script with experiment tracking (Rubric 4 - Model Building).

Loads the train/test splits, builds an imputation + Random Forest pipeline,
tunes it with GridSearchCV, and logs the experiment to MLflow:

* a PARENT run wraps the whole grid search and records the best parameters and
  the final held-out test metrics;
* one NESTED run per grid configuration records that configuration's parameters
  and its cross-validated score (mean + std), so the MLflow experiment contains
  one run for every combination explored during tuning - not only the winner.

The best pipeline is saved into the deployment folder so the workflow can commit
it back to the repo and the Streamlit app can load it.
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

    # PARENT run wraps the whole tuning job.
    with mlflow.start_run(run_name="rf_grid_search"):
        grid.fit(Xtrain[FEATURES], ytrain)

        # ---- log EVERY configuration explored during tuning as a nested run ----
        # One nested run per grid combination, each with its own parameters and
        # cross-validated F1 (mean + std). This is the full tuning record, not
        # just the winner.
        cv = grid.cv_results_
        n_candidates = len(cv["params"])
        for i in range(n_candidates):
            with mlflow.start_run(run_name=f"candidate_{i + 1}", nested=True):
                mlflow.log_params(cv["params"][i])
                mlflow.log_metric("mean_cv_f1", cv["mean_test_score"][i])
                mlflow.log_metric("std_cv_f1", cv["std_test_score"][i])
                mlflow.log_metric("rank_cv_f1", int(cv["rank_test_score"][i]))
        print(f"Logged {n_candidates} nested runs (one per grid configuration).")

        # ---- evaluate the best estimator on the held-out test set ----
        best = grid.best_estimator_
        preds = best.predict(Xtest[FEATURES])
        metrics = {
            "accuracy": accuracy_score(ytest, preds),
            "precision": precision_score(ytest, preds),
            "recall": recall_score(ytest, preds),
            "f1": f1_score(ytest, preds),
            "cv_best_f1": grid.best_score_,
        }

        # the PARENT run records the best params + the final test metrics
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
