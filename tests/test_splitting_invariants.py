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


def test_scaffold_split_preserves_ringless_molecules_and_analogue_groups():
    """Acyclic analogues cannot cross partitions; no samples are discarded."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from pharmatoxai.splitting import scaffold_group_keys

    smiles = [
        "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO",
        "CC(=O)O", "CCC(=O)O", "CCCC(=O)O",
        "c1ccccc1", "Cc1ccccc1",
        "C1CCCCC1", "CC1CCCCC1",
        "c1ccncc1", "Cc1ccncc1",
    ]
    df = pd.DataFrame({"SMILES": smiles}, index=range(100, 100 + len(smiles)))
    df["Scaffold"] = [
        MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
        for s in smiles
    ]
    # Also exercise missing precomputed scaffolds and cyclic recovery.
    df.loc[100, "Scaffold"] = np.nan
    df.loc[108, "Scaffold"] = None
    groups = scaffold_group_keys(df, "Scaffold", smiles_col="SMILES")
    assert len(groups) == len(df)
    assert groups.notna().all()
    assert groups.loc[108] == groups.loc[109] == "BM:c1ccccc1"
    assert groups.loc[100].startswith("ACYCLIC:")
    result = scaffold_split(
        df, "Scaffold", smiles_col="SMILES", test_size=0.3, random_state=7
    )
    assert_partition(df, *result)
    assert set(groups.loc[result[0]]).isdisjoint(set(groups.loc[result[1]]))
    again = scaffold_split(
        df, "Scaffold", smiles_col="SMILES", test_size=0.3, random_state=7
    )
    assert list(result[0]) == list(again[0])
    assert list(result[1]) == list(again[1])


def test_scaffold_split_rejects_unresolved_compounds_and_bad_groups():
    from pharmatoxai.splitting import scaffold_group_keys
    df = pd.DataFrame({
        "SMILES": ["CCO", "not_a_smiles", "c1ccccc1"],
        "Scaffold": ["", np.nan, "c1ccccc1"],
    })
    with pytest.raises(ValueError, match="Invalid or missing SMILES"):
        scaffold_split(df, "Scaffold", smiles_col="SMILES")
    with pytest.raises(ValueError, match="require smiles_col"):
        scaffold_split(df, "Scaffold")
    with pytest.raises(ValueError, match="acyclic_similarity_threshold"):
        scaffold_group_keys(df, "Scaffold", smiles_col="SMILES",
                            acyclic_similarity_threshold=0)


def test_scaffold_split_rejects_single_indivisible_acyclic_cluster():
    df = pd.DataFrame({"SMILES": ["CCO"] * 8, "Scaffold": [""] * 8})
    with pytest.raises(ValueError, match="independent scaffold"):
        scaffold_split(df, "Scaffold", smiles_col="SMILES")
