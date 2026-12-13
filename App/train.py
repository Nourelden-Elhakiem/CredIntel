"""Run from the repository root with python App/train.py."""

import json
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from credit.data import SEED, SOURCE, dataset, split
from credit.evaluate import metrics
from credit.modeling import candidates
from credit.schema import MODELS


def train():
    MODELS.mkdir(exist_ok=True)
    X, y, excluded = dataset()
    train_x, test_x, train_y, test_y = split(X, y)
    scores = pd.DataFrame({"actual": test_y})
    report = dict(
        source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
        excluded=excluded,
        eligible=len(y),
        approved=int(y.sum()),
        train=len(train_y),
        test=len(test_y),
        seed=SEED,
        models={},
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    # Fix all settings by train-only CV before evaluating any model on test data.
    fitted = {}
    for name, pipeline, grid in candidates():
        search = GridSearchCV(
            pipeline, grid, cv=cv, scoring="roc_auc", error_score="raise", n_jobs=2
        )
        search.fit(train_x, train_y)
        fitted[name] = search.best_estimator_
        folds = [
            float(search.cv_results_[f"split{i}_test_score"][search.best_index_])
            for i in range(5)
        ]
        report["models"][name] = dict(
            params=search.best_params_,
            folds=folds,
            cv_mean=float(np.mean(folds)),
            cv_sd=float(np.std(folds)),
        )
        print(name, search.best_params_, search.best_score_, flush=True)
    report["default"] = max(
        ("Random Forest", "XGBoost"), key=lambda k: report["models"][k]["cv_mean"]
    )
    for name, pipeline in fitted.items():
        info = report["models"][name]
        path = MODELS / (name.lower().replace(" ", "_") + ".joblib")
        joblib.dump(pipeline, path, compress=3)
        info.update(file=path.name, sha256=sha256(path.read_bytes()).hexdigest())
        scores[name] = pipeline.predict_proba(test_x)[:, 1].astype(float)
        info.update(metrics(test_y, scores[name].to_numpy()))
        print(name, info["accuracy"], info["roc_auc"], info["brier"], info["matrix"])
    stump = DecisionTreeClassifier(max_depth=1, random_state=SEED)
    stump.fit(train_x[["cibil_score"]], train_y)
    report["stump"] = dict(
        threshold=float(stump.tree_.threshold[0]),
        accuracy=stump.score(test_x[["cibil_score"]], test_y),
    )
    scores.to_csv(MODELS / "holdout.csv", lineterminator="\n")
    (MODELS / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    train()
