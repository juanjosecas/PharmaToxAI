"""Outer CV separates QSAR model selection from held-out evaluation."""
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import Pipeline

from pharmatoxai.training import validate_qsar_external_cv


def test_nested_cv_scores_and_training_only_imputation():
    rng = np.random.default_rng(13)
    X = pd.DataFrame({"x": rng.normal(size=30), "z": rng.normal(size=30)})
    X.loc[[0, 11, 21], "x"] = np.nan
    y = pd.Series(rng.normal(size=30))
    pipeline = Pipeline([("imputer", SimpleImputer()), ("model", Ridge())])
    inner = GridSearchCV(pipeline, {"model__alpha": [0.1, 1.0]}, cv=2, n_jobs=1)
    output = validate_qsar_external_cv(
        inner, X, y, cv=3, random_state=7, n_jobs=1, return_estimator=True
    )
    assert output["evaluation_scope"] == "outer_cross_validation"
    assert len(output["cv_results"]["test_score"]) == 3
    assert len(output["fold_indices"]) == 3
    for (train_idx, valid_idx), search in zip(
        output["fold_indices"], output["cv_results"]["estimator"]
    ):
        assert set(train_idx).isdisjoint(valid_idx)
        med = X.iloc[train_idx]["x"].mean()
        actual = search.best_estimator_.named_steps["imputer"].statistics_[0]
        assert actual == pytest.approx(med)
    assert "test_score" in output["summary"]


def test_group_cv_keeps_scaffold_groups_separate():
    X = pd.DataFrame({"x": np.arange(30, dtype=float)})
    y = pd.Series(np.linspace(-1, 1, 30))
    groups = np.repeat(np.arange(10), 3)
    result = validate_qsar_external_cv(
        Ridge(), X, y, cv=GroupKFold(n_splits=5),
        groups=groups, n_jobs=1
    )
    for train_idx, test_idx in result["fold_indices"]:
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])


def test_outer_cv_is_reproducible_with_fixed_seed():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(27, 3)))
    y = pd.Series(rng.normal(size=27))
    a = validate_qsar_external_cv(Ridge(), X, y, cv=3, random_state=21)
    b = validate_qsar_external_cv(Ridge(), X, y, cv=3, random_state=21)
    np.testing.assert_allclose(a["cv_results"]["test_score"], b["cv_results"]["test_score"])
    for (a_train, a_test), (b_train, b_test) in zip(a["fold_indices"], b["fold_indices"]):
        np.testing.assert_array_equal(a_train, b_train)
        np.testing.assert_array_equal(a_test, b_test)


def test_outer_cv_rejects_invalid_input():
    with pytest.raises(ValueError):
        validate_qsar_external_cv(Ridge(), np.zeros((4, 2)), np.zeros(3))
    with pytest.raises(ValueError):
        validate_qsar_external_cv(Ridge(), np.zeros((4, 2)), np.zeros(4), cv=1)
