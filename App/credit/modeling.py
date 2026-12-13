"""Small candidate grids, with the original four model families."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .data import SEED
from .schema import CATEGORIES, NUMERIC


def features(scale=False):
    return ColumnTransformer(
        [
            ("amounts", StandardScaler() if scale else "passthrough", NUMERIC),
            (
                "binary",
                OneHotEncoder(
                    categories=list(CATEGORIES.values()),
                    drop="first",
                    sparse_output=False,
                ),
                list(CATEGORIES),
            ),
        ],
        verbose_feature_names_out=False,
    )


def candidates():
    models = {
        "Logistic Regression": (
            LogisticRegression(random_state=SEED, max_iter=2000),
            {"C": [0.1, 1], "class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [5, 9], "min_samples_leaf": [2, 8]},
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=160, max_features=None, random_state=SEED, n_jobs=1
            ),
            {"min_samples_leaf": [2, 4], "class_weight": [None, "balanced"]},
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=180,
                learning_rate=0.1,
                subsample=0.8,
                random_state=SEED,
                eval_metric="logloss",
                n_jobs=1,
            ),
            {"max_depth": [3, 6], "colsample_bytree": [0.8, 1.0]},
        ),
    }
    for name, (model, params) in models.items():
        pipeline = Pipeline(
            [
                ("features", features(isinstance(model, LogisticRegression))),
                ("model", model),
            ]
        )
        yield name, pipeline, {"model__" + key: value for key, value in params.items()}
