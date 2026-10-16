"""Regression tests for train-only PCA in the QSAR cleaning workflow."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from pharmatoxai.feature_cleaning import DataCleaner


def test_pca_uses_training_basis_for_holdout():
    rng = np.random.default_rng(17)
    train = pd.DataFrame(rng.normal(size=(30, 4)), columns=list("abcd"))
    test = pd.DataFrame(rng.normal(loc=10, size=(8, 4)), columns=list("abcd"))
    combined = pd.concat([train.assign(source="train"), test.assign(source="test")], ignore_index=True)
    _, result = DataCleaner().run_pipeline(
        combined, impute=False, variance=False, correlation=False,
        remove_constant=False, remove_leverage=False, pca_reduce=True,
        pca_var_retained=0.95,
    )
    expected = PCA(n_components=0.95, svd_solver="full").fit(train)
    np.testing.assert_allclose(result["train_clean"].to_numpy(), expected.transform(train))
    np.testing.assert_allclose(result["test_clean"].to_numpy(), expected.transform(test))
    assert result["train_clean"].columns.tolist() == result["test_clean"].columns.tolist()


def test_pca_training_basis_unchanged_when_test_distribution_changes():
    rng = np.random.default_rng(18)
    train = pd.DataFrame(rng.normal(size=(30, 4)), columns=list("abcd"))
    test = pd.DataFrame(rng.normal(size=(8, 4)), columns=list("abcd"))

    def run(holdout):
        data = pd.concat([train.assign(source="train"), holdout.assign(source="test")], ignore_index=True)
        return DataCleaner().run_pipeline(
            data, impute=False, variance=False, correlation=False,
            remove_constant=False, remove_leverage=False, pca_reduce=True,
            pca_var_retained=0.95,
        )[1]["train_clean"].to_numpy()

    np.testing.assert_allclose(run(test), run(test * 100 + 500))
