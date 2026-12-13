import hashlib

import numpy as np
import pytest

from credit.data import SOURCE, dataset, split
from credit.evaluate import curves, metrics, reliability
from credit.explain import explain, global_effects
from credit.inference import INTERACTIVE, holdout, load_model, predict, report
from credit.schema import FIELDS


def test_split_and_target():
    X, y, excluded = dataset()
    train, test, _, actual = split(X, y)
    assert (len(X), int(y.sum()), excluded) == (4241, 2640, 28)
    assert not train.index.intersection(test.index).size
    assert not X.duplicated().any() and list(X) == FIELDS
    assert actual.equals(holdout().actual)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == report()["source_sha256"]


@pytest.mark.parametrize("name", list(report()["models"]))
def test_published_results(name):
    pipeline = load_model(name)
    X, y, _ = dataset()
    train, test, _, actual = split(X, y)
    if name == "Logistic Regression":
        assert pipeline[0].named_transformers_["amounts"].n_samples_seen_ == len(train)
    score = predict(pipeline, test)["model_score"].values
    np.testing.assert_allclose(score, holdout()[name], atol=1e-6)
    info = report()["models"][name]
    for key, value in metrics(actual, score).items():
        np.testing.assert_allclose(value, info[key], atol=1e-6)
    assert len(info["folds"]) == 5
    assert np.std(info["folds"]) == pytest.approx(info["cv_sd"])
    assert np.mean(info["folds"]) == pytest.approx(info["cv_mean"])
    assert sum(row[2] for row in reliability(actual, score)) == len(actual)
    for x, y in curves(actual, score):
        assert len(x) == len(y) > 1 and np.isfinite([x, y]).all()


@pytest.mark.parametrize("name", INTERACTIVE)
def test_explanations_and_row_parity(name):
    X, global_values = global_effects(name)
    assert global_values.shape == (256, 11)
    local, base = explain(name, X.iloc[:1])
    np.testing.assert_allclose(local.iloc[0], global_values.iloc[0], atol=1e-5)
    assert np.isfinite(base)
    model = load_model(name)
    one = predict(model, X.iloc[:1].loc[:, FIELDS[::-1]])
    assert one.model_score.iloc[0] == pytest.approx(
        predict(model, X).model_score.iloc[0]
    )
    assert set(predict(model, X.iloc[:1], 0).prediction) == {"Approved"}
    with pytest.raises(ValueError):
        predict(model, X, 1.01)
