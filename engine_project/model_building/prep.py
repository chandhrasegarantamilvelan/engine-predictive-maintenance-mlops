"""
Data preparation script (Rubric 3 - Data Preparation).

Loads the registered dataset, cleans it, standardises the column names, and
makes a stratified train/test split. The four split files are written to the
repo root so the workflow can hand them to the model-training job as an artifact.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("engine_project", "data", "engine_data.csv")

RENAME_MAP = {
    "Engine rpm": "engine_rpm",
    "Lub oil pressure": "lub_oil_pressure",
    "Fuel pressure": "fuel_pressure",
    "Coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "Coolant temp": "coolant_temp",
    "Engine Condition": "engine_condition",
}

TARGET = "engine_condition"


def main():
    df = pd.read_csv(DATA_PATH)

    # --- cleaning: drop exact duplicate rows (none expected, kept for the record) ---
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate row(s).")

    # standardise column names to snake_case
    df = df.rename(columns=RENAME_MAP)

    # "Remove unnecessary columns": there is no id / index / constant column to
    # drop here; all six features are predictive sensors, so we keep every one.
    # Outliers are kept on purpose: pressure/temperature extremes plausibly
    # encode real fault conditions and the tree model is robust to them.

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # stratified 80/20 split so the class balance is preserved in both sets
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # save at the repo root - the workflow uploads these as an artifact
    Xtrain.to_csv("Xtrain.csv", index=False)
    Xtest.to_csv("Xtest.csv", index=False)
    ytrain.to_csv("ytrain.csv", index=False)
    ytest.to_csv("ytest.csv", index=False)

    print("Data preparation complete.")
    print(f"Xtrain: {Xtrain.shape}  |  Xtest: {Xtest.shape}")
    print(f"ytrain: {ytrain.shape}  |  ytest: {ytest.shape}")
    print(f"Train positive rate: {ytrain.mean():.4f}  |  Test positive rate: {ytest.mean():.4f}")
    print("Saved: Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")


if __name__ == "__main__":
    main()
