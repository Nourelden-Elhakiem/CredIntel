"""Canonical raw input contract for both Streamlit and training."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Datasets"
MODELS = ROOT / "Models"
SAMPLE = DATA / "Sample (Try streamlit).csv"
MONEY = [
    "income_annum",
    "loan_amount",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
MAX_AMOUNT = 1_000_000_000
RANGES = {"no_of_dependents": (0, 5), "loan_term": (1, 30), "cibil_score": (300, 900)}
CATEGORIES = {"education": ["Graduate", "Not Graduate"], "self_employed": ["No", "Yes"]}
NUMERIC = ["no_of_dependents", *MONEY[:2], "loan_term", "cibil_score", *MONEY[2:]]
FIELDS = NUMERIC + list(CATEGORIES)
LABELS = dict(
    zip(
        FIELDS,
        [
            "Dependents",
            "Annual income",
            "Loan amount",
            "Term",
            "CIBIL score",
            "Residential assets",
            "Commercial assets",
            "Luxury assets",
            "Bank assets",
            "Education",
            "Self-employed",
        ],
        strict=True,
    )
)


def normal(name):
    name = re.sub(r"[\s-]+", "_", str(name).strip().lower())
    return re.sub(r"[^a-z0-9_]", "", name)


def validate(frame, *, drop_extra=False):
    """Fail the whole request with row positions instead of silently filling values."""
    if frame.empty:
        raise ValueError("No applicant rows found.")
    df = frame.copy()
    df.columns = [normal(c) for c in df]
    if not df.columns.is_unique or "" in df.columns:
        raise ValueError("Use unique, nonempty column names.")
    # Also accept the two binary indicators from the original train/test exports.
    for field, choices in CATEGORIES.items():
        legacy = normal(f"{field}_ {choices[1]}")
        if legacy in df:
            if field in df:
                raise ValueError(f"Provide only one encoding of {field}.")
            df[field] = (
                df.pop(legacy)
                .astype("string")
                .str.strip()
                .map({"0": choices[0], "1": choices[1]})
            )
    missing = [c for c in FIELDS if c not in df]
    if missing:
        raise ValueError("Missing columns — " + ", ".join(missing))
    if not drop_extra and set(df) - set(FIELDS):
        raise ValueError(
            "Unexpected columns. Remove them or enable ignoring extra columns."
        )

    def check(field, values, expected):
        bad = np.flatnonzero(values.isna())
        if bad.size:
            rows = ", ".join(str(i + 1) for i in bad[:5])
            raise ValueError(
                f"{field} · expected {expected}. Check data row(s) {rows}."
            )

    clean = pd.DataFrame(index=df.index)
    for key in NUMERIC:
        low, high = RANGES.get(key, (int(key in MONEY[:2]), MAX_AMOUNT))
        raw = df[key].astype("string").str.strip()
        values = pd.to_numeric(
            raw.where(raw.str.fullmatch(r"[0-9]+(?:\.0+)?")), errors="coerce"
        )
        values = values.where(values.between(low, high))
        check(key, values, f"whole numbers from {low:,} to {high:,}")
        clean[key] = values.astype("int64")
    for key, choices in CATEGORIES.items():
        values = (
            df[key]
            .astype("string")
            .str.strip()
            .str.lower()
            .map({x.lower(): x for x in choices})
        )
        check(key, values, " or ".join(choices))
        clean[key] = values.astype(object)
    return clean[FIELDS]
