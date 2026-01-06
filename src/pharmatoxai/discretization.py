"""
Discretization utilities for continuous pharmacokinetic endpoints.

This module provides functions to convert continuous variables into
categorical bins using various strategies (binary threshold, multiclass bins,
or quantile-based binning).

Designed for ADMET/QSAR workflows where continuous endpoints need to be
converted to classification targets.
"""

from typing import Optional, List, Union
import numpy as np
import pandas as pd


def discretize_endpoint(
    data: Union[np.ndarray, pd.Series, List],
    strategy: str = 'binary',
    thresholds: Optional[List[float]] = None,
    labels: Optional[List[str]] = None
) -> Union[np.ndarray, pd.Series]:
    """
    Discretize continuous values into categorical bins.
    
    Supports three strategies:
    - 'binary': Single threshold splits data into two classes
    - 'multiclass': Multiple thresholds define class boundaries
    - 'quantile': Equal-frequency bins based on data distribution
    
    Args:
        data: Array-like or pandas Series with continuous values
        strategy: Discretization strategy ('binary', 'multiclass', 'quantile')
        thresholds: List of threshold values or number of quantiles.
                   For 'binary': single value [threshold]. Default: [30]
                   For 'multiclass': list of boundaries [t1, t2, t3, ...]. Required.
                   For 'quantile': list with single int [n_bins]. Default: [4] (quartiles)
                   Note: Default threshold of 30 is a conventional value in PK studies;
                   always specify thresholds appropriate for your endpoint and units.
        labels: Optional list of category names. If None, uses integers.
                Length must match number of resulting classes.
    
    Returns:
        Array or Series of integer labels or string labels if provided.
        Maintains same type as input (array returns array, Series returns Series).
        NaN values are preserved in the output.
    
    Raises:
        ValueError: If strategy is invalid, thresholds are missing/invalid,
                   or labels length doesn't match number of classes.
    
    Examples:
        # Binary classification (threshold at 30)
        >>> values = pd.Series([10, 25, 35, 50, np.nan])
        >>> discretize_endpoint(values, strategy='binary', thresholds=[30])
        0    0
        1    0
        2    1
        3    1
        4    NaN
        dtype: float64
        
        # Binary with custom labels
        >>> discretize_endpoint(values, strategy='binary', thresholds=[30], 
        ...                     labels=['Low', 'High'])
        0     Low
        1     Low
        2    High
        3    High
        4     NaN
        dtype: object
        
        # Multiclass with boundaries
        >>> discretize_endpoint(values, strategy='multiclass', 
        ...                     thresholds=[20, 40])
        0    0
        1    1
        2    1
        3    2
        4    NaN
        dtype: float64
        
        # Quantile-based (3 equal-frequency bins)
        >>> discretize_endpoint(values, strategy='quantile', thresholds=[3])
        0    0
        1    0
        2    1
        3    2
        4    NaN
        dtype: float64
        
        # Integration with DataFrame (creating new column)
        >>> df = pd.DataFrame({'endpoint': [10, 25, 35, 50]})
        >>> df['endpoint_class'] = discretize_endpoint(
        ...     df['endpoint'], strategy='binary', thresholds=[30], 
        ...     labels=['Low', 'High']
        ... )
    """
    # Validate strategy
    valid_strategies = ['binary', 'multiclass', 'quantile']
    if strategy not in valid_strategies:
        raise ValueError(
            f"Invalid strategy '{strategy}'. Must be one of {valid_strategies}"
        )
    
    # Convert input to pandas Series for easier handling
    is_series_input = isinstance(data, pd.Series)
    if is_series_input:
        original_index = data.index
        series = data.copy()
    else:
        series = pd.Series(data)
    
    # Validate that we have numeric data
    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError("Input data must be numeric")
    
    # Handle thresholds parameter
    if thresholds is None:
        if strategy == 'binary':
            # Default threshold of 30 is a conventional value used in pharmacokinetics
            # for endpoints like clearance (mL/min/kg). Users should specify thresholds
            # appropriate for their specific endpoint and units.
            thresholds = [30]
        elif strategy == 'quantile':
            # Default to quartiles (4 bins) as this provides balanced granularity
            # for exploratory analysis while maintaining statistical power in each bin.
            thresholds = [4]
        else:  # multiclass
            raise ValueError("thresholds parameter is required for 'multiclass' strategy")
    
    if not isinstance(thresholds, (list, tuple, np.ndarray)):
        raise ValueError("thresholds must be a list, tuple, or array")
    
    thresholds = list(thresholds)
    
    # Store NaN mask to preserve NaN values
    nan_mask = series.isna()
    
    # Get non-null values for processing
    valid_data = series[~nan_mask]
    
    # Handle empty or all-NaN data
    if len(valid_data) == 0:
        result = pd.Series(np.nan, index=series.index)
        if is_series_input:
            result.index = original_index
        return result if is_series_input else result.values
    
    # Apply discretization strategy
    if strategy == 'binary':
        if len(thresholds) != 1:
            raise ValueError("Binary strategy requires exactly one threshold value")
        
        threshold = thresholds[0]
        if not isinstance(threshold, (int, float)):
            raise ValueError("Threshold must be a numeric value")
        
        # Create binary classes: 0 if below threshold, 1 if above/equal
        discretized = (valid_data >= threshold).astype(int)
        n_classes = 2
        
    elif strategy == 'multiclass':
        if len(thresholds) < 1:
            raise ValueError("Multiclass strategy requires at least one threshold")
        
        # Validate thresholds are numeric and sorted
        for t in thresholds:
            if not isinstance(t, (int, float)):
                raise ValueError("All thresholds must be numeric values")
        
        sorted_thresholds = sorted(thresholds)
        if sorted_thresholds != thresholds:
            raise ValueError("Thresholds must be provided in ascending order")
        
        # Use np.digitize to assign bins
        # bins: (-inf, t1], (t1, t2], (t2, t3], (t3, inf]
        discretized = pd.Series(
            np.digitize(valid_data, sorted_thresholds),
            index=valid_data.index
        )
        n_classes = len(thresholds) + 1
        
    elif strategy == 'quantile':
        if len(thresholds) != 1:
            raise ValueError("Quantile strategy requires exactly one value: number of bins")
        
        n_bins = thresholds[0]
        if not isinstance(n_bins, int) or n_bins < 2:
            raise ValueError("Number of quantile bins must be an integer >= 2")
        
        # Use pd.qcut for equal-frequency binning
        try:
            discretized = pd.qcut(
                valid_data,
                q=n_bins,
                labels=False,
                duplicates='drop'
            )
        except ValueError as e:
            # Handle cases where there aren't enough unique values
            raise ValueError(
                f"Cannot create {n_bins} quantile bins. "
                f"Data may have too few unique values or inappropriate range. "
                f"Original error: {e}"
            )
        
        # Get actual number of classes created (may be less if duplicates='drop')
        n_classes = discretized.nunique()
    
    # Validate labels if provided
    if labels is not None:
        if not isinstance(labels, (list, tuple)):
            raise ValueError("labels must be a list or tuple")
        if len(labels) != n_classes:
            raise ValueError(
                f"Number of labels ({len(labels)}) must match number of classes ({n_classes})"
            )
        # Map integer classes to string labels
        label_map = {i: labels[i] for i in range(n_classes)}
        discretized = discretized.map(label_map)
    
    # Reconstruct full series with NaN values preserved
    result = pd.Series(np.nan, index=series.index, dtype=object if labels else float)
    result[~nan_mask] = discretized
    
    # Convert to appropriate dtype if no labels
    if labels is None:
        result = result.astype(float)  # Keep as float to preserve NaN
    
    # Return in same format as input
    if is_series_input:
        result.index = original_index
        return result
    else:
        return result.values
