"""Regression tests: all data-dependent preprocessing stays inside CV folds."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from pharmatoxai.training import cross_validate_model, train_qsar_regression


def test_cross_validation_imputation_is_fold_local():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0, 90.0, 110.0],
                      "b": [3.0, 2.0, 1.0, 4.0, 5.0, 6.0]})
    y = pd.Series([1., 2., 3., 4., 5., 6.])
    result = cross_validate_model(LinearRegression(), X, y, cv=3,
                                  manage_nan="median", verbose=0)
    # The fold-fitted estimator must retain its own fold-specific imputer.
    from sklearn.model_selection import KFold
    folds = list(KFold(n_splits=3, shuffle=True, random_state=42).split(X))
    estimators = result["cv_objects"]["estimator"]
    assert len(estimators) == 3
    for (train_idx, _), fold_model in zip(folds, estimators):
        assert "cv_imputer" in fold_model.named_steps
        expected = np.nanmedian(X.iloc[train_idx]["a"].to_numpy())
        observed = fold_model.named_steps["cv_imputer"].statistics_[0]
        np.testing.assert_allclose(observed, expected)
    assert X["a"].isna().sum() == 1


def test_regression_rfe_is_part_of_fitted_pipeline():
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(28, 12)), columns=[f"f{i}" for i in range(12)])
    y = pd.Series(X["f0"] * 2 + rng.normal(scale=0.2, size=len(X)))
    result = train_qsar_regression(X, y, model_type="lasso", tune=False,
                                   run_rfe=True, rfe_estimator="lasso", cv=3,
                                   impute_nan="median", n_jobs=1)
    model = result["model"]
    assert isinstance(model, Pipeline)
    assert "imputer" in model.named_steps
    assert "rfe" in model.named_steps
    assert model.named_steps["rfe"].support_.sum() >= 1
    assert model.predict(X).shape == (len(X),)
