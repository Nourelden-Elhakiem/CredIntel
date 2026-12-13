"""Shared scoring for the prediction form and CSV uploads."""

import json
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd

from .schema import FIELDS, MODELS, validate

INTERACTIVE = ("XGBoost", "Random Forest")


def report():
    return json.loads((MODELS / "evaluation.json").read_text(encoding="utf-8"))


def load_model(name):
    spec = report()["models"][name]
    path = MODELS / spec["file"]
    if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(
            "Model checksum failed. Restore the trusted project files or retrain."
        )
    # Only load the trusted local release. Never load uploaded model files.
    pipeline = joblib.load(path)
    if list(pipeline.feature_names_in_) != FIELDS or list(pipeline.classes_) != [0, 1]:
        raise ValueError("Incompatible model schema or class order.")
    return pipeline


def predict(pipeline, data, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("The score threshold must lie between 0 and 1.")
    result = validate(data)
    score = pipeline.predict_proba(result)[:, 1].astype(float)
    result["model_score"] = score
    result["prediction"] = np.where(score >= threshold, "Approved", "Rejected")
    return result


def holdout():
    return pd.read_csv(
        MODELS / "holdout.csv", index_col="loan_id", float_precision="round_trip"
    )
