"""Regression tests for internal validation preprocessing, kNN AD and PCA eigenvalues."""
import numpy as np
import pandas as pd
import pytest


def test_nn_validation_scaler_is_fitted_only_on_training_rows():
    pytest.importorskip("torch")
    from sklearn.model_selection import train_test_split
    from pharmatoxai.nn_training import _prepare_nn_internal_validation

    X = np.arange(30, dtype=float).reshape(10, 3)
    X[0, 0] = 10000.0
    y = np.arange(10, dtype=float)
    indices, _ = train_test_split(np.arange(10), test_size=0.3, random_state=42)
    train_x, train_y, val_x, val_y, all_x, all_y, scaler, info = (
        _prepare_nn_internal_validation(
            X, y, manage_nan="median", val_split=0.3,
            random_state=42, stratify=False
        )
    )
    np.testing.assert_allclose(scaler.mean_, X[indices].mean(axis=0))
    np.testing.assert_allclose(train_x.mean(axis=0), 0, atol=1e-12)
    assert len(val_x) == 3
    assert len(all_x) == 10


def test_nn_imputation_uses_training_values():
    pytest.importorskip("torch")
    from sklearn.model_selection import train_test_split
    from pharmatoxai.nn_training import _prepare_nn_internal_validation

    X = np.arange(30, dtype=float).reshape(10, 3)
    X[0, 0] = np.nan
    y = np.arange(10, dtype=float)
    indices, _ = train_test_split(np.arange(10), test_size=0.3, random_state=42)
    expected = np.nanmedian(X[indices], axis=0)
    *_, scaler, info = _prepare_nn_internal_validation(
        X, y, manage_nan="median", val_split=0.3,
        random_state=42, stratify=False
    )
    np.testing.assert_allclose(info["fill_values"], expected)


def test_knn_ad_calibration_excludes_self_neighbor():
    from pharmatoxai.evaluation import calibrate_ad_thresholds, applicability_domain_flags

    Z = np.array([[0.0], [1.0], [3.0], [8.0], [15.0], [24.0]])
    thresholds = calibrate_ad_thresholds(Z, k=1)
    # Leave-one-out nearest distances: [1, 1, 2, 5, 7, 9].
    assert thresholds["KNN"] == pytest.approx(np.quantile([1, 1, 2, 5, 7, 9], 0.95))
    flags = applicability_domain_flags(Z, np.array([[50.0]]), thresholds, k=1)
    assert bool(flags["kNN_flag"].iloc[0])


def test_pca_returns_covariance_eigenvalues():
    from sklearn.decomposition import PCA
    from pharmatoxai.eda import run_pca

    X = pd.DataFrame({"a": [1., 2., 4., 7., 11.],
                      "b": [2., 6., 3., 9., 12.]})
    coords, explained, eigenvalues = run_pca(
        X, n_components=2, scaler=None, correct_nan=False
    )
    expected = PCA(n_components=2, random_state=42).fit(X)
    np.testing.assert_allclose(eigenvalues, expected.explained_variance_)
    np.testing.assert_allclose(explained, expected.explained_variance_ratio_)
