"""
Data splitting utilities including stratified and scaffold splitting.
"""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    n_bins: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train-test split for regression tasks.
    
    Bins the target variable and performs stratified splitting to ensure
    similar distributions in train and test sets.
    
    Args:
        X: Feature dataframe
        y: Target series
        test_size: Proportion of test set (default: 0.2)
        n_bins: Number of bins for stratification (default: 5)
        random_state: Random state for reproducibility
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    # Create bins for stratification
    y_binned = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    
    # Perform stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y_binned, random_state=random_state
    )
    
    print(f"Train set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Test set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    
    return X_train, X_test, y_train, y_test


def scaffold_split(
    smiles_list: list,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scaffold-based train-test split.
    
    Groups molecules by their Bemis-Murcko scaffold and splits by scaffold
    to ensure train and test sets have structurally diverse molecules.
    
    Args:
        smiles_list: List of SMILES strings
        y: Target series
        test_size: Proportion of test set (default: 0.2)
        random_state: Random state for reproducibility
        
    Returns:
        Tuple of (train_indices, test_indices)
    """
    # Generate scaffolds
    scaffolds = {}
    for idx, smiles in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                scaffold = "invalid"
            else:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaffold = "invalid"
        
        if scaffold not in scaffolds:
            scaffolds[scaffold] = []
        scaffolds[scaffold].append(idx)
    
    # Sort scaffolds by size
    scaffold_sets = sorted(scaffolds.values(), key=lambda x: len(x), reverse=True)
    
    # Split scaffolds into train and test
    np.random.seed(random_state)
    train_indices = []
    test_indices = []
    
    train_size = int(len(smiles_list) * (1 - test_size))
    
    for scaffold_set in scaffold_sets:
        if len(train_indices) < train_size:
            train_indices.extend(scaffold_set)
        else:
            test_indices.extend(scaffold_set)
    
    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    
    print(f"Number of scaffolds: {len(scaffolds)}")
    print(f"Train set size: {len(train_indices)} ({len(train_indices)/len(smiles_list)*100:.1f}%)")
    print(f"Test set size: {len(test_indices)} ({len(test_indices)/len(smiles_list)*100:.1f}%)")
    
    return train_indices, test_indices


def temporal_split(
    X: pd.DataFrame,
    y: pd.Series,
    date_column: str,
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Temporal train-test split based on dates.
    
    Args:
        X: Feature dataframe with date column
        y: Target series
        date_column: Name of the date column
        test_size: Proportion of test set (default: 0.2)
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    # Sort by date
    sorted_indices = X[date_column].argsort()
    split_point = int(len(X) * (1 - test_size))
    
    train_indices = sorted_indices[:split_point]
    test_indices = sorted_indices[split_point:]
    
    X_train = X.iloc[train_indices].drop(columns=[date_column])
    X_test = X.iloc[test_indices].drop(columns=[date_column])
    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]
    
    print(f"Train set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Test set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    
    return X_train, X_test, y_train, y_test
