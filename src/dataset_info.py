"""
Dataset inspection and column configuration module.

This module provides simple utilities for basic dataset inspection,
column configuration, and computing dataset statistics.
No transformations are applied to the data.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def configure_columns(
    df: pd.DataFrame,
    smiles_col: str,
    target_col: str
) -> Dict[str, Any]:
    """
    Configure and validate SMILES and target columns.
    
    Args:
        df: Input DataFrame
        smiles_col: Name of the SMILES column
        target_col: Name of the target column
        
    Returns:
        Dictionary with column configuration:
        - smiles_col: SMILES column name
        - target_col: Target column name
        - extra_cols: List of remaining column names
        
    Raises:
        ValueError: If columns don't exist in DataFrame
    """
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in DataFrame")
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    extra_cols = [col for col in df.columns if col not in [smiles_col, target_col]]
    
    return {
        "smiles_col": smiles_col,
        "target_col": target_col,
        "extra_cols": extra_cols
    }


def basic_counts(
    df: pd.DataFrame,
    smiles_col: str,
    target_col: str
) -> Dict[str, int]:
    """
    Compute basic counts for the dataset.
    
    Args:
        df: Input DataFrame
        smiles_col: Name of the SMILES column
        target_col: Name of the target column
        
    Returns:
        Dictionary with total_rows, missing_smiles, missing_target, unique_smiles
        
    Raises:
        ValueError: If columns don't exist in DataFrame
    """
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in DataFrame")
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    return {
        "total_rows": len(df),
        "missing_smiles": int(df[smiles_col].isna().sum()),
        "missing_target": int(df[target_col].isna().sum()),
        "unique_smiles": int(df[smiles_col].nunique(dropna=True))
    }

def plots(
    df: pd.DataFrame,
    target_col: str
) -> None:
    """
    Generate basic plots for the target column.
    
    Args:
        df: Input DataFrame
        target_col: Name of the target column
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    col_data = df[target_col].dropna()
    
    plt.figure(figsize=(8, 6))
    
    if pd.api.types.is_numeric_dtype(col_data):
        plt.subplot(1, 2, 1)
        plt.hist(col_data, bins=20, color='skyblue', edgecolor='black')
        plt.title('Target Distribution (Histogram)')
        plt.xlabel('Value')
        plt.ylabel('Frequency')
        
        plt.subplot(1, 2, 2)
        pd.plotting.boxplot(col_data, vert=False)
        plt.title('Target Distribution (Boxplot)')
        plt.xlabel('Value')
        
    else:
        plt.subplot(1, 1, 1)
        value_counts = col_data.value_counts()
        value_counts.plot(kind='bar', color='skyblue', edgecolor='black')
        plt.title('Target Distribution (Bar Plot)')
        plt.xlabel('Category')
        plt.ylabel('Count')
    
    plt.tight_layout()
    plt.show()


def target_summary(
    df: pd.DataFrame,
    target_col: str,
    plot: bool = False
) -> Dict[str, Any]:
    """
    Compute summary statistics for the target column.
    
    For numeric: min, max, mean, median. For non-numeric: value counts.
    
    Args:
        df: Input DataFrame
        target_col: Name of the target column
        
    Returns:
        Dictionary with summary statistics
        
    Raises:
        ValueError: If column doesn't exist or is empty
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    col_data = df[target_col]
    
    if col_data.isna().all():
        raise ValueError(f"Target column '{target_col}' is empty (all values are missing)")
    
    col_data_clean = col_data.dropna()

    if plot:
        plots(df, target_col)
    
    if pd.api.types.is_numeric_dtype(col_data_clean):
        return {
            "min": float(col_data_clean.min()),
            "max": float(col_data_clean.max()),
            "mean": float(col_data_clean.mean()),
            "median": float(col_data_clean.median()),
            "std": float(col_data_clean.std()),
            "mode": float(col_data_clean.mode().iloc[0]),
            "count": int(col_data_clean.count()),
            "skewness": float(col_data_clean.skew()),
            "kurtosis": float(col_data_clean.kurt()),
        }
    else:
        value_counts = col_data_clean.value_counts()
        return {str(k): int(v) for k, v in value_counts.items()}
