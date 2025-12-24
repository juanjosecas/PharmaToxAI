"""
Descriptor preprocessing utilities for QSAR/QSPR modeling.

This module provides simple functions for cleaning numeric descriptor data.
No modeling, no feature engineering, no chemistry decisions.
"""

import numpy as np
import pandas as pd


def remove_nan_inf(X: pd.DataFrame) -> pd.DataFrame:
    """
    Replace infinities with NaN and drop columns containing any NaN.
    
    Args:
        X: Input DataFrame with numeric descriptors
        
    Returns:
        DataFrame with columns containing NaN or inf removed
    """
    X_clean = X.copy()
    X_clean = X_clean.replace([np.inf, -np.inf], np.nan)
    X_clean = X_clean.dropna(axis=1, how='any')
    return X_clean


def remove_low_variance(X: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """
    Remove columns with variance at or below threshold.
    
    Args:
        X: Input DataFrame with numeric descriptors
        threshold: Variance threshold (default: 0.0)
        
    Returns:
        DataFrame with low-variance columns removed
    """
    X_clean = X.copy()
    variances = X_clean.var(ddof=0)
    columns_to_keep = variances[variances > threshold].index
    return X_clean[columns_to_keep]


def remove_correlated(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """
    Remove one column from each pair with absolute correlation above threshold.
    
    Uses upper triangle strategy to ensure deterministic removal.
    For each correlated pair, removes the second column (higher index).
    
    Args:
        X: Input DataFrame with numeric descriptors
        threshold: Correlation threshold (default: 0.95)
        
    Returns:
        DataFrame with highly correlated columns removed
    """
    X_clean = X.copy()
    corr_matrix = X_clean.corr().abs()
    
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    
    columns_to_drop = [
        column for column in upper_triangle.columns
        if any(upper_triangle[column] > threshold)
    ]
    
    return X_clean.drop(columns=columns_to_drop)


def clean_descriptors(
    X: pd.DataFrame,
    var_threshold: float = 0.0,
    corr_threshold: float = 0.95
) -> pd.DataFrame:
    """
    Apply full descriptor cleaning pipeline.
    
    Steps applied in order:
    1. Remove NaN and inf values
    2. Remove low-variance columns
    3. Remove correlated columns
    
    Args:
        X: Input DataFrame with numeric descriptors
        var_threshold: Variance threshold (default: 0.0)
        corr_threshold: Correlation threshold (default: 0.95)
        
    Returns:
        Cleaned DataFrame
    """
    X_clean = remove_nan_inf(X)
    X_clean = remove_low_variance(X_clean, threshold=var_threshold)
    X_clean = remove_correlated(X_clean, threshold=corr_threshold)
    return X_clean
