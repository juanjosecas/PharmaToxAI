"""Descriptor cleaning: training-only decisions and stable alignment."""
import numpy as np
import pandas as pd
import pytest

from pharmatoxai.feature_cleaning import (
    impute_median_train,
    remove_correlated,
    remove_low_variance,
    remove_nan_inf,
    DataCleaner,
)


def test_train_median_imputation_does_not_use_test_values():
    train = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [0., 1., 2.]})
    test = pd.DataFrame({"a": [np.nan, 1000000.0], "b": [3., 4.]})
    train_imp, test_imp = impute_median_train(train, test)
    assert train_imp.loc[1, "a"] == pytest.approx(2.0)
    assert test_imp.loc[0, "a"] == pytest.approx(2.0)
    pd.testing.assert_frame_equal(train, pd.DataFrame({"a": [1., np.nan, 3.], "b": [0., 1., 2.]}))


def test_remove_low_variance_and_correlated_descriptors():
    X = pd.DataFrame({
        "constant": [1., 1., 1., 1., 1.],
        "signal": [0., 1., 2., 3., 4.],
        "duplicate": [0., 2., 4., 6., 8.],
        "other": [1., 3., 2., 0., 4.],
    })
    filtered = remove_low_variance(X)
    assert "constant" not in filtered
    selected = remove_correlated(filtered, threshold=0.99)
    assert "signal" in selected
    assert "duplicate" not in selected
    assert "other" in selected


def test_nan_threshold_is_strictly_greater_and_infinity_is_missing():
    X = pd.DataFrame({"keep": [1., 2., 3., np.nan],
                      "drop": [1., np.inf, np.nan, 4.]})
    result = remove_nan_inf(X, max_nan_frac=0.25)
    assert list(result) == ["keep"]
    assert np.isnan(X["drop"].iloc[2])  # Original input is untouched.


def test_data_cleaner_fits_feature_filters_only_on_train():
    train = pd.DataFrame({
        "x": [1., 2., 3., 4., 5., 6.],
        "y": [0., 0., 0., 0., 0., 0.],
        "target": [1., 2., 3., 4., 5., 6.],
    })
    test = pd.DataFrame({
        "x": [1000., 2000.],
        "y": [10., 20.],
        "target": [-100., -200.],
    })
    cleaner = DataCleaner(target_col="target")
    features = cleaner.load_features(train, test)
    _, result = cleaner.run_pipeline(
        features, impute=False, variance=True, var_thresh=0.0,
        correlation=False, remove_constant=False, remove_leverage=False,
    )
    assert result["final_features"] == ["x"]
    assert result["train_clean"].shape == (6, 1)
    assert result["test_clean"].shape == (2, 1)
    assert list(result["test_clean"]["x"]) == [1000., 2000.]
