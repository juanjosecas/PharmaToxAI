"""
Data cleaning utilities including variance filtering and outlier detection.
"""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import IsolationForest


def variance_filter(
    X: pd.DataFrame, threshold: float = 0.01
) -> Tuple[pd.DataFrame, list]:
    """
    Remove features with low variance.
    
    Args:
        X: Input feature dataframe
        threshold: Variance threshold (default: 0.01)
        
    Returns:
        Tuple of (filtered dataframe, list of selected feature names)
    """
    selector = VarianceThreshold(threshold=threshold)
    
    # Fit and transform
    X_filtered = selector.fit_transform(X)
    
    # Get selected feature names
    selected_features = X.columns[selector.get_support()].tolist()
    
    # Create filtered dataframe
    X_filtered_df = pd.DataFrame(X_filtered, columns=selected_features, index=X.index)
    
    print(f"Original features: {X.shape[1]}")
    print(f"Features after variance filtering: {len(selected_features)}")
    print(f"Removed {X.shape[1] - len(selected_features)} low-variance features")
    
    return X_filtered_df, selected_features


def outlier_detection(
    X: pd.DataFrame,
    y: pd.Series = None,
    contamination: float = 0.1,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """
    Detect outliers using Isolation Forest.
    
    Args:
        X: Input feature dataframe
        y: Target values (optional)
        contamination: Expected proportion of outliers (default: 0.1)
        random_state: Random state for reproducibility
        
    Returns:
        Tuple of (filtered X, filtered y if provided, outlier mask)
    """
    # Initialize Isolation Forest
    iso_forest = IsolationForest(
        contamination=contamination, random_state=random_state, n_jobs=n_jobs
    )
    
    # Fit and predict
    outlier_labels = iso_forest.fit_predict(X)
    
    # -1 for outliers, 1 for inliers
    inlier_mask = outlier_labels == 1
    
    # Filter data
    X_filtered = X[inlier_mask]
    
    print(f"Original samples: {len(X)}")
    print(f"Inliers: {np.sum(inlier_mask)}")
    print(f"Outliers detected and removed: {np.sum(~inlier_mask)}")
    
    if y is not None:
        y_filtered = y[inlier_mask]
        return X_filtered, y_filtered, inlier_mask
    
    return X_filtered, None, inlier_mask


def remove_missing_values(
    X: pd.DataFrame, y: pd.Series = None, threshold: float = 0.1, fill_value=None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Remove features and samples with too many missing values.
    
    Args:
        X: Input feature dataframe
        y: Target values (optional)
        threshold: Maximum allowed fraction of missing values (default: 0.1)
        fill_value: Value to fill missing values (if None, rows with missing values are removed). The options are:
            - None: Remove rows with any missing values
            - scalar value: Fill missing values with this value
            - 'mean': Fill missing values with the mean of the column
            - 'median': Fill missing values with the median of the column
            - 'mode': Fill missing values with the mode of the column
            - 'ffill': Forward fill missing values
            - 'bfill': Backward fill missing values

        
    Returns:
        Tuple of (cleaned X, cleaned y if provided)
    """
    # Remove features with too many missing values
    feature_missing = X.isnull().sum() / len(X)
    features_to_keep = feature_missing[feature_missing <= threshold].index
    X_cleaned = X[features_to_keep].copy()
    
    print(f"Removed {X.shape[1] - len(features_to_keep)} features with >{threshold*100}% missing values")
    
    # Remove samples with any missing values
    if y is not None:
        complete_mask = ~X_cleaned.isnull().any(axis=1)
        X_cleaned = X_cleaned[complete_mask]
        y_cleaned = y[complete_mask]
        
        print(f"Removed {np.sum(~complete_mask)} samples with missing values")
        
        return X_cleaned, y_cleaned
    
    return X_cleaned, None
