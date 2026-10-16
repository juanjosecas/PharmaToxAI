"""Scientific invariants for QSAR train/test splitting."""
import numpy as np
import pandas as pd
import pytest

from pharmatoxai.splitting import random_split, stratified_split, scaffold_split


@pytest.fixture
def qsar_df():
    return pd.DataFrame({
        "SMILES": [f"mol_{i}" for i in range(60)],
        "Activity": np.arange(60, dtype=float),
        "Scaffold": np.repeat([f"scaffold_{i}" for i in range(12)], 5),
    }, index=pd.Index(np.arange(100, 160), name="compound_id"))


def assert_partition(df, train_idx, test_idx, train_df, test_df):
    train_ids, test_ids = set(train_idx), set(test_idx)
    assert train_ids.isdisjoint(test_ids), "Sample leakage: train and test overlap"
    assert train_ids | test_ids == set(df.index)
    assert set(train_df.index) == train_ids
    assert set(test_df.index) == test_ids


def test_random_split_is_reproducible_and_disjoint(qsar_df):
    a = random_split(qsar_df, test_size=0.2, random_state=91)
    b = random_split(qsar_df, test_size=0.2, random_state=91)
    assert_partition(qsar_df, *a)
    assert list(a[0]) == list(b[0])
    assert list(a[1]) == list(b[1])
    assert len(a[1]) == 12


def test_stratified_split_preserves_partition_and_activity_ranges(qsar_df):
    a = stratified_split(qsar_df, target_col="Activity", test_size=0.2,
                         n_bins=3, random_state=42)
    assert_partition(qsar_df, *a)
    # Equal-sized activity quantiles should be represented in both sets.
    bins = pd.qcut(qsar_df["Activity"], q=3, labels=False)
    assert set(bins.loc[a[0]]) == {0, 1, 2}
    assert set(bins.loc[a[1]]) == {0, 1, 2}


def test_scaffold_split_has_no_scaffold_leakage(qsar_df):
    a = scaffold_split(qsar_df, scaffold_col="Scaffold",
                       test_size=0.25, random_state=7)
    assert_partition(qsar_df, *a)
    assert set(a[2]["Scaffold"]).isdisjoint(set(a[3]["Scaffold"]))
    b = scaffold_split(qsar_df, scaffold_col="Scaffold",
                       test_size=0.25, random_state=7)
    assert list(a[0]) == list(b[0])
    assert list(a[1]) == list(b[1])


def test_scaffold_split_rejects_all_missing_scaffolds(qsar_df):
    qsar_df["Scaffold"] = np.nan
    with pytest.raises(ValueError):
        scaffold_split(qsar_df, scaffold_col="Scaffold")
