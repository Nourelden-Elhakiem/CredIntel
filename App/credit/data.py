"""Deterministic quality rules. No population statistics before the split."""

import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import DATA, FIELDS, validate

SOURCE = DATA / "loan_approval_dataset.csv"
SEED = 42


def dataset():
    raw = pd.read_csv(SOURCE, skipinitialspace=True)
    if set(raw) != set(FIELDS) | {"loan_id", "loan_status"} or raw.isna().any().any():
        raise ValueError("Unexpected source schema or missing data.")
    raw = raw.set_index("loan_id", verify_integrity=True)
    y = raw.pop("loan_status").str.strip().map({"Approved": 1, "Rejected": 0})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("Expected both Approved and Rejected labels only.")
    invalid = raw.residential_assets_value < 0
    X = validate(raw.loc[~invalid])
    if X.duplicated().any():
        raise ValueError(
            "Duplicate applicant features. Review grouping before splitting."
        )
    return X, y.loc[X.index], int(invalid.sum())


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
