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


def test_per_endpoint_thresholds_and_calibration(data):
    from pharmatoxai.multilabel import optimize_multilabel_thresholds
    X, y = data
    train, val = np.arange(65), np.arange(65, 90)
    model = train_qsar_multilabel(
        X.iloc[train], y.iloc[train], model_type="logistic", cv=3
    )["model"]
    thresholds = optimize_multilabel_thresholds(
        model, X.iloc[val], y.iloc[val], grid=[0.2, 0.5, 0.8]
    )
    assert list(thresholds.index) == list(y.columns)
    assert set(thresholds).issubset({0.2, 0.5, 0.8})
    out = evaluate_multilabel_model(
        model, X.iloc[val], y.iloc[val], threshold=thresholds.to_numpy()
    )
    assert "mcc" in out["per_label"].columns
    assert "specificity" in out["per_label"].columns
    assert "brier_score" in out["per_label"].columns
    assert np.isfinite(out["per_label"]["brier_score"]).all()
    with pytest.raises(ValueError, match="threshold"):
        evaluate_multilabel_model(model, X.iloc[val], y.iloc[val], threshold=[0.5])


def test_grouped_cv_and_validation(data):
    X, y = data
    groups = pd.Series(np.repeat(np.arange(30), 3), index=X.index)
    result = train_qsar_multilabel(
        X, y, model_type="logistic", cv=3, groups=groups, n_jobs=1
    )
    assert result["training"]["cv_type"] == "GroupKFold"
    assert len(result["cv_details"]["test_f1_micro"]) == 3
    with pytest.raises(ValueError, match="distinct groups"):
        train_qsar_multilabel(
            X, y, model_type="logistic", cv=3, groups=pd.Series(["x"] * len(X), index=X.index)
        )
    with pytest.raises(ValueError, match="align"):
        train_qsar_multilabel(X, y, model_type="logistic", groups=groups.iloc[::-1])
