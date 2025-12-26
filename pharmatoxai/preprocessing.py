"""
Descriptor preprocessing utilities for QSAR/QSPR modeling.

This module provides simple functions for cleaning numeric descriptor data.
No modeling, no feature engineering, no chemistry decisions.
"""

from typing import List
import numpy as np
import pandas as pd

# removes custom columns
def remove_columns(
    X: pd.DataFrame,
    columns_to_remove: List[str]
) -> pd.DataFrame:
    """
    Remove specified columns from the DataFrame.
    
    Args:
        X: Input DataFrame with numeric descriptors
        columns_to_remove: List of column names to remove
    Returns:
        DataFrame with specified columns removed
    """
    X_clean = X.copy()
    X_clean = X_clean.drop(columns=columns_to_remove, errors='ignore')
    return X_clean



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

def clean_vif(
    X: pd.DataFrame,
    vif_threshold: float = 10.0
) -> pd.DataFrame:
    """
    Remove columns with Variance Inflation Factor (VIF) above threshold.
    
    Args:
        X: Input DataFrame with numeric descriptors
        vif_threshold: VIF threshold (default: 10.0)
        
    Returns:
        DataFrame with high-VIF columns removed
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X_clean = X.copy()
    while True:
        vif_data = pd.DataFrame()
        vif_data["VIF"] = [
            variance_inflation_factor(X_clean.values, i)
            for i in range(X_clean.shape[1])
        ]
        vif_data["Feature"] = X_clean.columns
        
        max_vif = vif_data["VIF"].max()
        if max_vif > vif_threshold:
            feature_to_drop = vif_data.loc[vif_data["VIF"] == max_vif, "Feature"].values[0]
            X_clean = X_clean.drop(columns=[feature_to_drop])
        else:
            break
            
    return X_clean


def clean_descriptors(
    X: pd.DataFrame,
    var_threshold: float = 0.0,
    corr_threshold: float = 0.95,
    vif_threshold: float = None
) -> pd.DataFrame:
    """
    Apply full descriptor cleaning pipeline.
    
    Steps applied in order:
    1. Remove NaN and inf values
    2. Remove low-variance columns
    3. Remove correlated columns
    4. Remove high-VIF columns (if vif_threshold is not None)
    
    Args:
        X: Input DataFrame with numeric descriptors
        var_threshold: Variance threshold (default: 0.0)
        corr_threshold: Correlation threshold (default: 0.95)
        vif_threshold: VIF threshold (default: None, if None skip VIF step)
        
    Returns:
        Cleaned DataFrame
    """
    X_clean = remove_nan_inf(X)
    X_clean = remove_low_variance(X_clean, threshold=var_threshold)
    X_clean = remove_correlated(X_clean, threshold=corr_threshold)
    if vif_threshold is not None:
        X_clean = clean_vif(X_clean, vif_threshold=vif_threshold)

    return X_clean
