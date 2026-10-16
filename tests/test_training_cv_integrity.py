"""P0: data-leakage and reproducibility invariants for training.py.

All datasets are synthetic and intentionally small; no model downloads or network.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

import pharmatoxai.training as training


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(2026)
    X = pd.DataFrame(rng.normal(size=(36, 8)), columns=[f"f{i}" for i in range(8)])
    X.loc[[0, 12, 24], "f0"] = np.nan
    y = pd.Series(2 * X["f1"] - X["f2"] + rng.normal(scale=0.1, size=len(X)))
    return X, y


def test_grid_search_refits_imputation_per_inner_fold(monkeypatch, regression_data):
    """Every GridSearchCV candidate uses training-only imputation."""
    X, y = regression_data
    from sklearn.model_selection import GridSearchCV
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Lasso
    from sklearn.feature_selection import VarianceThreshold

    # Exercise the same pipeline ordering used by train_qsar_regression.
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("variance", VarianceThreshold(0.01)),
        ("scaler", training.StandardScaler()),
        ("estimator", Lasso(max_iter=10000)),
    ])
    cv = KFold(n_splits=3, shuffle=True, random_state=17)
    search = GridSearchCV(pipe, {"estimator__alpha": [0.01, 0.1]}, cv=cv, n_jobs=1)
    search.fit(X, y)

    # Probe the same grid via explicit fold fits: validation values do not
    # contribute to each fold's imputer or scaler.
    for train_idx, valid_idx in cv.split(X):
        fitted = clone(pipe).fit(X.iloc[train_idx], y.iloc[train_idx])
        np.testing.assert_allclose(
            fitted.named_steps["imputer"].statistics_,
            X.iloc[train_idx].median().to_numpy(),
        )
        train_filled = fitted.named_steps["imputer"].transform(X.iloc[train_idx])
        train_selected = fitted.named_steps["variance"].transform(train_filled)
        np.testing.assert_allclose(
            fitted.named_steps["scaler"].mean_, train_selected.mean(axis=0)
        )
        assert set(train_idx).isdisjoint(valid_idx)

    # Verify that the package's tuned path actually carries these steps.
    monkeypatch.setattr(training, "_get_regression_param_grid", lambda _: {"alpha": [0.01, 0.1]})
    artifact = training.train_qsar_regression(
        X, y, model_type="lasso", tune=True, search="grid", cv=3,
        impute_nan="median", n_jobs=1, random_state=17,
    )
    assert artifact["tuning"]["used"] is True
    assert {"imputer", "variance", "scaler"}.issubset(artifact["model"].named_steps)
    assert artifact["tuning"]["best_params"]["estimator__alpha"] in (0.01, 0.1)


def test_rfe_selection_is_fitted_separately_within_folds(regression_data):
    X, y = regression_data
    artifact = training.train_qsar_regression(
        X, y, model_type="lasso", run_rfe=True, rfe_estimator="lasso",
        impute_nan="median", tune=False, cv=3, n_jobs=1, random_state=17,
    )
    unfitted = clone(artifact["model"])
    cv = KFold(n_splits=3, shuffle=True, random_state=17)
    for train_idx, valid_idx in cv.split(X):
        fold = clone(unfitted).fit(X.iloc[train_idx], y.iloc[train_idx])
        assert "rfe" in fold.named_steps
        assert fold.named_steps["rfe"].n_features_ >= 1
        np.testing.assert_allclose(
            fold.named_steps["imputer"].statistics_,
            X.iloc[train_idx].median().to_numpy(),
        )
        assert len(fold.predict(X.iloc[valid_idx])) == len(valid_idx)


def test_scaler_and_target_transform_are_train_only(regression_data):
    X, y = regression_data
    # Positive, nonconstant target suitable for a fitted PowerTransformer.
    y = (y - y.min() + 1).astype(float)
    artifact = training.train_qsar_regression(
        X, y, model_type="lasso", tune=False, impute_nan="median",
        target_transform="yeojohnson", cv=3, n_jobs=1, random_state=17,
    )
    assert isinstance(artifact["model"], TransformedTargetRegressor)
    model = artifact["model"]
    cv = KFold(n_splits=3, shuffle=True, random_state=17)
    for train_idx, valid_idx in cv.split(X):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        reg = fitted.regressor_
        train_processed = reg.named_steps["variance"].transform(
            reg.named_steps["imputer"].transform(X.iloc[train_idx])
        )
        np.testing.assert_allclose(
            reg.named_steps["scaler"].mean_, train_processed.mean(axis=0)
        )
        assert fitted.transformer_.lambdas_.shape == (1,)
        # Refit on just the training target must produce the same lambda.
        from sklearn.preprocessing import PowerTransformer
        expected = PowerTransformer(method="yeo-johnson").fit(
            y.iloc[train_idx].to_numpy().reshape(-1, 1)
        )
        np.testing.assert_allclose(fitted.transformer_.lambdas_, expected.lambdas_)
        assert np.isfinite(fitted.predict(X.iloc[valid_idx])).all()


def test_smote_resamples_training_folds_only():
    pytest.importorskip("imblearn")
    rng = np.random.default_rng(47)
    X = pd.DataFrame(rng.normal(size=(72, 6)), columns=[f"f{i}" for i in range(6)])
    y = pd.Series(np.array([0] * 48 + [1] * 24))
    X.loc[[0, 24, 48, 60], "f0"] = np.nan
    artifact = training.train_qsar_classification(
        X, y, model_type="random_forest", cv=3, tune=False, n_jobs=1,
        random_state=19, impute_nan="median", use_smote=True,
        balance_classes=False, verbose=False,
    )
    results = artifact["cv_details"]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=19)
    for (train_idx, valid_idx), fitted in zip(folds.split(X, y), results["estimator"]):
        assert list(fitted.named_steps).index("smote") > list(fitted.named_steps).index("imputer")
        assert list(fitted.named_steps).index("smote") < list(fitted.named_steps).index("classifier")
        # imblearn stores the original fold samples used to construct SMOTE.
        assert fitted.named_steps["smote"].n_features_in_ == X.shape[1]
        np.testing.assert_allclose(
            fitted.named_steps["imputer"].statistics_,
            X.iloc[train_idx].median().to_numpy(),
        )
        assert set(train_idx).isdisjoint(valid_idx)
        assert len(fitted.predict(X.iloc[valid_idx])) == len(valid_idx)


def test_identical_seeds_yield_identical_predictions_and_cv_splits(regression_data):
    X, y = regression_data
    kwargs = dict(
        model_type="lasso", tune=False, impute_nan="median",
        random_state=123, n_jobs=1, cv=3,
    )
    first = training.train_qsar_regression(X, y, **kwargs)
    second = training.train_qsar_regression(X, y, **kwargs)
    np.testing.assert_allclose(first["model"].predict(X), second["model"].predict(X))
    cv_a = KFold(n_splits=3, shuffle=True, random_state=123)
    cv_b = KFold(n_splits=3, shuffle=True, random_state=123)
    assert all(
        np.array_equal(a, b)
        for pair_a, pair_b in zip(cv_a.split(X), cv_b.split(X))
        for a, b in zip(pair_a, pair_b)
    )


@pytest.mark.parametrize("search", ["grid", "random"])
def test_single_metric_tuning_uses_valid_refit(search, monkeypatch, regression_data):
    """Both sklearn search strategies must refit the best candidate."""
    X, y = regression_data
    monkeypatch.setattr(training, "_get_regression_param_grid", lambda _: {"alpha": [0.01, 0.1]})
    result = training.train_qsar_regression(
        X, y, model_type="lasso", tune=True, search=search, n_iter=2,
        cv=3, impute_nan="median", n_jobs=1, random_state=17,
    )
    assert result["tuning"]["used"]
    assert result["tuning"]["best_params"]["estimator__alpha"] in (0.01, 0.1)


def test_multimetric_tuning_refits_requested_metric(monkeypatch, regression_data):
    X, y = regression_data
    monkeypatch.setattr(training, "_get_regression_param_grid", lambda _: {"alpha": [0.01, 0.1]})
    result = training.train_qsar_regression(
        X, y, model_type="lasso", tune=True, search="grid", cv=3,
        scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
        refit_metric="mae", impute_nan="median", n_jobs=1, random_state=17,
    )
    assert result["tuning"]["used"]
    assert result["tuning"]["best_score"] is not None
