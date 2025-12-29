"""
Dataset splitting strategies for QSAR/QSPR modeling.

This module provides reproducible train/test splitting functions:
- Stratified split based on target distribution
- Scaffold split based on Bemis-Murcko scaffolds
- Combined split (scaffold-first, stratified within scaffolds)

All functions preserve original DataFrame indices and are deterministic.
"""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from rdkit.Chem.Scaffolds import MurckoScaffold


def stratified_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    n_bins: int = 10,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index]:
    """
    Stratified train-test split for regression tasks.

    Uses quantile binning on target variable to ensure similar
    distributions in train and test sets.

    Args:
        df: Input DataFrame
        target_col: Name of target column
        test_size: Proportion of test set (0 < test_size < 1)
        n_bins: Number of bins for stratification
        random_state: Random state for reproducibility

    Returns:
        Tuple of (train_idx, test_idx) as pd.Index objects
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    if not (0 < test_size < 1):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    df_clean = df.dropna(subset=[target_col])

    if len(df_clean) == 0:
        raise ValueError("No valid rows after dropping missing target values")

    y_binned = pd.qcut(df_clean[target_col], q=n_bins, labels=False, duplicates="drop")

    train_idx, test_idx = train_test_split(
        df_clean.index,
        test_size=test_size,
        stratify=y_binned,
        random_state=random_state,
    )

        # also, get the splits as full pandas dataframes
    test_df = df.loc[test_idx]
    train_df = df.loc[train_idx]

    return train_idx, test_idx, train_df, test_df


def scaffold_split(
    df: pd.DataFrame,
    mol_col: str = "mol",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index]:
    """
    Scaffold-based train-test split using Bemis-Murcko scaffolds.

    Groups molecules by scaffold and assigns entire scaffolds to
    test set until test_size is reached. Larger scaffolds assigned first.

    Args:
        df: Input DataFrame
        mol_col: Name of molecule column (RDKit Mol objects)
        test_size: Proportion of test set (0 < test_size < 1)
        random_state: Random state for scaffold shuffle

    Returns:
        Tuple of (train_idx, test_idx) as pd.Index objects
    """
    if mol_col not in df.columns:
        raise ValueError(f"Molecule column '{mol_col}' not found in DataFrame")

    if not (0 < test_size < 1):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    scaffolds = {}
    for idx in df.index:
        mol = df.loc[idx, mol_col]
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaffold = "invalid"

        if scaffold not in scaffolds:
            scaffolds[scaffold] = []
        scaffolds[scaffold].append(idx)

    scaffold_sets = list(scaffolds.values())
    scaffold_sets.sort(key=lambda x: len(x), reverse=True)

    np.random.seed(random_state)
    np.random.shuffle(scaffold_sets)
    scaffold_sets.sort(key=lambda x: len(x), reverse=True)

    train_size = int(len(df) * (1 - test_size))
    train_indices = []
    test_indices = []

    for scaffold_set in scaffold_sets:
        if len(train_indices) < train_size:
            train_indices.extend(scaffold_set)
        else:
            test_indices.extend(scaffold_set)

    train_idx = pd.Index(train_indices)
    test_idx = pd.Index(test_indices)

        # also, get the splits as full pandas dataframes
    test_df = df.loc[test_idx]
    train_df = df.loc[train_idx]

    return train_idx, test_idx, train_df, test_df


def combined_split(
    df: pd.DataFrame,
    target_col: str,
    mol_col: str = "mol",
    test_size: float = 0.2,
    n_bins: int = 10,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index]:
    """
    Combined scaffold and stratified split.

    Uses scaffold-based splitting while considering target distribution.
    Test set contains only unseen scaffolds, assigned based on scaffold size
    and random shuffle to approximate the target test_size.

    Args:
        df: Input DataFrame
        target_col: Name of target column
        mol_col: Name of molecule column (RDKit Mol objects)
        test_size: Proportion of test set (0 < test_size < 1)
        n_bins: Number of bins for stratification (not used, for API compatibility)
        random_state: Random state for reproducibility

    Returns:
        Tuple of (train_idx, test_idx) as pd.Index objects

    Note:
        This function prioritizes scaffold separation over exact stratification.
        The target_col and n_bins parameters are accepted for API consistency
        but scaffold integrity is the primary constraint.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    train_idx, test_idx = scaffold_split(
        df=df, mol_col=mol_col, test_size=test_size, random_state=random_state
    )

        # also, get the splits as full pandas dataframes
    test_df = df.loc[test_idx]
    train_df = df.loc[train_idx]

    return train_idx, test_idx, train_df, test_df


def mixed_split(
    df: pd.DataFrame,
    target_col: str,
    mol_col: str = "mol",
    test_size: float = 0.2,
    n_bins: int = 10,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index]:
    """
    Mixed scaffold and stratified split.

    First performs scaffold-based splitting to ensure scaffold separation.
    Then applies stratified sampling within the remaining data to refine
    the train/test split based on target distribution.

    Args:
        df: Input DataFrame
        target_col: Name of target column
        mol_col: Name of molecule column (RDKit Mol objects)
        test_size: Proportion of test set (0 < test_size < 1)
        n_bins: Number of bins for stratification
        random_state: Random state for reproducibility
    Returns:
        Tuple of (train_idx, test_idx) as pd.Index objects
    """

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    scaffold_train_idx, scaffold_test_idx = scaffold_split(
        df=df, mol_col=mol_col, test_size=test_size, random_state=random_state
    )

    df_remaining = df.drop(index=scaffold_test_idx)

    strat_train_idx, strat_test_idx = stratified_split(
        df=df_remaining,
        target_col=target_col,
        test_size=test_size,
        n_bins=n_bins,
        random_state=random_state,
    )

    final_train_idx = pd.Index(scaffold_train_idx).union(strat_train_idx)
    final_test_idx = pd.Index(scaffold_test_idx).union(strat_test_idx)

    # also, get the splits as full pandas dataframes
    final_test_df = df.loc[final_test_idx]
    final_train_df = df.loc[final_train_idx]

    return final_train_idx, final_test_idx, final_train_df, final_test_df


def random_split(
    df: pd.DataFrame, target_col: str, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.Index, pd.Index]:
    """
    Random train-test split.

    Args:
        df: Input DataFrame
        target_col: Name of target column
        test_size: Proportion of test set (0 < test_size < 1)
        random_state: Random state for reproducibility

    Returns:
        Tuple of (train_idx, test_idx) as pd.Index objects
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    train_idx, test_idx = train_test_split(
        df.index, test_size=test_size, random_state=random_state
    )

        # also, get the splits as full pandas dataframes
    test_df = df.loc[test_idx]
    train_df = df.loc[train_idx]

    return pd.Index(train_idx), pd.Index(test_idx), train_df, test_df


# the complete function


def split_dataset(
    df: pd.DataFrame,
    target_col: str,
    mol_col: str = "mol",
    method: str = "stratified",
    test_size: float = 0.2,
    n_bins: int = 10,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index]:
    """
    General dataset splitting function.

    Selects splitting strategy based on method parameter.

    Args:
        df: Input DataFrame
        target_col: Name of target column
        mol_col: Name of molecule column (RDKit Mol objects)
        method: Splitting method ('stratified', 'scaffold', 'combined', 'mixed')
        test_size: Proportion of test set (0 < test_size < 1)
        n_bins: Number of bins for stratification
        random_state: Random state for reproducibility

    Returns:
        Tuple of (train_idx, test_idx) as pd.Index objects
    """
    if method == "stratified":
        return stratified_split(df, target_col, test_size, n_bins, random_state)
    elif method == "scaffold":
        return scaffold_split(df, mol_col, test_size, random_state)
    elif method == "combined":
        return combined_split(df, target_col, mol_col, test_size, n_bins, random_state)
    elif method == "mixed":
        return mixed_split(df, target_col, mol_col, test_size, n_bins, random_state)
    elif method == "random":
        return random_split(df, target_col, test_size, random_state)
    else:
        raise ValueError(f"Unsupported splitting method: {method}")
