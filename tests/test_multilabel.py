"""Synthetic multilabel QSAR invariants, no external datasets."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.base import clone

from pharmatoxai.multilabel import train_qsar_multilabel, evaluate_multilabel_model


@pytest.fixture
def data():
    rng = np.random.default_rng(2026)
    X = pd.DataFrame(rng.normal(size=(90, 8)), columns=[f"f{i}" for i in range(8)])
    y = pd.DataFrame({
        "A": (X.f0 + 0.2 * rng.normal(size=90) > 0).astype(int),
        "B": (X.f1 - X.f2 > 0).astype(int),
        "C": (X.f3 > 0).astype(int),
    })
    X.loc[[0, 10, 30], "f4"] = np.nan
    return X, y


def test_pipeline_cv_and_predictions(data):
    X, y = data
    result = train_qsar_multilabel(X, y, model_type="logistic", cv=3, n_jobs=1)
    assert result["task"] == "multilabel_classification"
    assert result["performance_scope"] == "training_resubstitution"
    assert len(result["cv_summary"]) == 7
    model = result["model"]
    scores = model.predict_proba(X)
    assert scores.shape == y.shape
    assert np.all((scores >= 0) & (scores <= 1))
    evaluated = evaluate_multilabel_model(model, X, y)
    assert list(evaluated["per_label"].index) == list(y.columns)
    assert 0 <= evaluated["metrics"]["hamming_loss"] <= 1
    for train, validation in KFold(3, shuffle=True, random_state=42).split(X):
        fold = clone(model).fit(X.iloc[train], y.iloc[train].to_numpy())
        np.testing.assert_allclose(
            fold.named_steps["imputer"].statistics_,
            X.iloc[train].median().to_numpy(),
        )
        assert set(train).isdisjoint(validation)


def test_undefined_auc_and_target_order(data):
    X, y = data
    model = train_qsar_multilabel(X, y, model_type="logistic", cv=3)["model"]
    test_y = y.iloc[:12].copy()
    test_y["A"] = 0
    out = evaluate_multilabel_model(model, X.iloc[:12], test_y)
    assert np.isnan(out["per_label"].loc["A", "roc_auc"])
    assert np.isnan(out["per_label"].loc["A", "average_precision"])
    with pytest.raises(ValueError, match="order"):
        evaluate_multilabel_model(model, X, y[list(reversed(y.columns))])


@pytest.mark.parametrize("mutation", ["missing", "nonbinary", "constant"])
def test_invalid_targets_rejected(data, mutation):
    X, y = data
    if mutation == "missing":
        y.loc[0, "A"] = np.nan
    elif mutation == "nonbinary":
        y.loc[0, "A"] = 2
    else:
        y["A"] = 0
    with pytest.raises(ValueError):
        train_qsar_multilabel(X, y, model_type="logistic", cv=3)


def test_threshold_and_metrics(data):
    X, y = data
    model = train_qsar_multilabel(X, y, model_type="logistic", cv=3)["model"]
    output = evaluate_multilabel_model(model, X, y, threshold=0.2)
    assert output["predictions"].to_numpy().sum() >= evaluate_multilabel_model(
        model, X, y, threshold=0.8
    )["predictions"].to_numpy().sum()
    assert np.isfinite(output["metrics"]["roc_auc_macro"])
    with pytest.raises(ValueError):
        evaluate_multilabel_model(model, X, y, threshold=1.1)
