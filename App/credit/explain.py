"""Tree SHAP explains model output. The two supported estimators use different units."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import dataset
from .inference import INTERACTIVE, holdout, load_model
from .schema import FIELDS, validate


@lru_cache(maxsize=2)
def explainer(name):
    import shap

    if name not in INTERACTIVE:
        raise ValueError("Choose a supported tree ensemble.")
    pipeline = load_model(name)
    return pipeline, shap.TreeExplainer(
        pipeline.named_steps["model"], feature_perturbation="tree_path_dependent"
    )


def explain(name, rows):
    pipeline, tree = explainer(name)
    X = validate(rows)
    values = tree(pipeline.named_steps["features"].transform(X))
    if name == "Random Forest":
        contributions, base = values.values[:, :, 1], values.base_values[:, 1]
        reconstructed = base + contributions.sum(axis=1)
    else:
        contributions, base = values.values, values.base_values
        reconstructed = expit(base + contributions.sum(axis=1))
    if not np.allclose(reconstructed, pipeline.predict_proba(X)[:, 1], atol=1e-5):
        raise ValueError("Explanation did not reconstruct the model score.")
    return pd.DataFrame(contributions, index=X.index, columns=FIELDS), float(base[0])


@lru_cache(maxsize=2)
def global_effects(name):
    X, _, _ = dataset()
    test = X.loc[holdout().index]
    sample = test.sample(n=min(256, len(test)), random_state=42)
    return sample, explain(name, sample)[0]
