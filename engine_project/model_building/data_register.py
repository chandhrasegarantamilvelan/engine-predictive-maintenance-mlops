"""
Data registration / validation script (Rubric 1 - Data Registration).

Reads the dataset committed inside the repo, confirms every expected column is
present, and prints a short summary for the pipeline logs. Exits non-zero if a
required column is missing so the workflow fails early instead of training on
bad data.
"""

import os
import sys
import pandas as pd

DATA_PATH = os.path.join("engine_project", "data", "engine_data.csv")

# The real CSV header uses spaces / mixed case (profiled from the file), not the
# underscore names sometimes quoted in the brief. prep.py standardises these.
EXPECTED_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition",
]

TARGET = "Engine Condition"


def main():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: dataset not found at {DATA_PATH}")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        print("ERROR: the dataset is missing expected columns:", missing)
        sys.exit(1)

    print("Dataset registered successfully.")
    print("-" * 50)
    print(f"Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")
    print("\nColumn dtypes:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    print(f"\nTarget distribution ('{TARGET}'):")
    print(df[TARGET].value_counts())
    print("\nTarget distribution (proportion):")
    print(df[TARGET].value_counts(normalize=True).round(3))
    print("-" * 50)
    print("Validation passed: all expected columns are present.")


if __name__ == "__main__":
    main()
