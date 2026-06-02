"""
Discretization utilities for continuous pharmacokinetic endpoints.

This module provides functions to convert continuous variables into
categorical bins using various strategies (binary threshold, multiclass bins,
or quantile-based binning).

Designed for ADMET/QSAR workflows where continuous endpoints need to be
converted to classification targets.
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Union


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
        # Mapping: value < 30 → Class 0, value >= 30 → Class 1
        >>> values = pd.Series([10, 25, 35, 50, np.nan])
        >>> discretize_endpoint(values, strategy='binary', thresholds=[30])
        0    0      # 10 < 30 → Class 0
        1    0      # 25 < 30 → Class 0
        2    1      # 35 >= 30 → Class 1
        3    1      # 50 >= 30 → Class 1
        4    NaN    # NaN preserved
        dtype: float64
        
        # Binary with custom labels - THIS IS WHAT YOU GET:
        # value < 30 → "Low" (index 0), value >= 30 → "High" (index 1)
        >>> discretize_endpoint(values, strategy='binary', thresholds=[30], 
        ...                     labels=['Low', 'High'])
        0     Low      # 10 < 30 → "Low"
        1     Low      # 25 < 30 → "Low"
        2    High      # 35 >= 30 → "High"
        3    High      # 50 >= 30 → "High"
        4     NaN      # NaN preserved
        dtype: object
        
        # Multiclass with boundaries [20, 40]
        # Mapping: value <= 20 → Class 0, 20 < value <= 40 → Class 1, value > 40 → Class 2
        >>> discretize_endpoint(values, strategy='multiclass', 
        ...                     thresholds=[20, 40], labels=['Low', 'Medium', 'High'])
        0     Low     # 10 <= 20 → "Low"
        1   Medium    # 20 < 25 <= 40 → "Medium"
        2   Medium    # 20 < 35 <= 40 → "Medium"
        3     High    # 50 > 40 → "High"
        4     NaN     # NaN preserved
        dtype: object
        
        # Quantile-based (3 equal-frequency bins)
        # Data is split into 3 bins with approximately equal number of samples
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
        # Mapping: value < threshold → 0, value >= threshold → 1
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
        # With thresholds [t1, t2, t3]:
        #   value <= t1 → Class 0
        #   t1 < value <= t2 → Class 1
        #   t2 < value <= t3 → Class 2
        #   value > t3 → Class 3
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


def explain_discretization(
    strategy: str = 'binary',
    thresholds: Optional[List[float]] = None,
    labels: Optional[List[str]] = None,
    data_sample: Optional[Union[np.ndarray, pd.Series, List]] = None
) -> pd.DataFrame:
    """
    Generate a detailed explanation of how discretization maps values to classes.
    
    This function shows exactly how the thresholds work and what class/label
    each range of values gets assigned to. Useful for verification and understanding
    before applying discretization to your full dataset.
    
    Args:
        strategy: Discretization strategy ('binary', 'multiclass', 'quantile')
        thresholds: List of threshold values
        labels: List of category names for the classes
        data_sample: Optional sample data to show actual value→class mappings
    
    Returns:
        pandas DataFrame with columns:
        - 'Class' or 'Class_Label': The resulting class (0, 1, 2, ... or actual label)
        - 'Condition': Human-readable condition that triggers this class
        - 'Example_Values': Example values that would get this class
    
    Examples:
        # Understand binary discretization with threshold 100
        >>> explain_discretization(
        ...     strategy='binary',
        ...     thresholds=[100],
        ...     labels=['Low', 'High']
        ... )
           Class_Label          Condition          Example_Values
        0        Low      value < 100        [0, 25, 50, 99]
        1       High      value >= 100     [100, 150, 200, ...]
        
        # Understand multiclass discretization with thresholds [50, 100]
        >>> explain_discretization(
        ...     strategy='multiclass',
        ...     thresholds=[50, 100],
        ...     labels=['Low', 'Medium', 'High']
        ... )
          Class_Label           Condition              Example_Values
        0        Low     value <= 50      [0, 25, 40, 50]
        1     Medium     50 < value <= 100  [75, 80, 100]
        2       High      value > 100     [150, 200, ...]
    """
    valid_strategies = ['binary', 'multiclass', 'quantile']
    if strategy not in valid_strategies:
        raise ValueError(f"Invalid strategy '{strategy}'. Must be one of {valid_strategies}")
    
    if thresholds is None:
        if strategy == 'binary':
            thresholds = [30]
        elif strategy == 'quantile':
            thresholds = [4]
        else:
            raise ValueError("thresholds parameter is required for 'multiclass' strategy")
    
    thresholds = list(thresholds)
    
    explanation_data = []
    
    if strategy == 'binary':
        if len(thresholds) != 1:
            raise ValueError("Binary strategy requires exactly one threshold value")
        
        threshold = thresholds[0]
        class_label = labels[0] if labels else '0'
        class_label_high = labels[1] if labels else '1'
        
        explanation_data.append({
            'Class': 0,
            'Class_Label': class_label,
            'Condition': f'value < {threshold}',
            'Boundary': f'[-∞, {threshold})',
            'Example_Values': f'[0, {threshold//2}, {threshold-1}]'
        })
        explanation_data.append({
            'Class': 1,
            'Class_Label': class_label_high,
            'Condition': f'value >= {threshold}',
            'Boundary': f'[{threshold}, +∞)',
            'Example_Values': f'[{threshold}, {threshold*1.5:.0f}, {threshold*2:.0f}]'
        })
    
    elif strategy == 'multiclass':
        if len(thresholds) < 1:
            raise ValueError("Multiclass strategy requires at least one threshold")
        
        sorted_thresholds = sorted(thresholds)
        
        # First bin: value <= first threshold
        class_label = labels[0] if labels else '0'
        explanation_data.append({
            'Class': 0,
            'Class_Label': class_label,
            'Condition': f'value <= {sorted_thresholds[0]}',
            'Boundary': f'[-∞, {sorted_thresholds[0]}]',
            'Example_Values': f'[0, {sorted_thresholds[0]//2}, {sorted_thresholds[0]}]'
        })
        
        # Middle bins
        for i in range(len(sorted_thresholds) - 1):
            class_label = labels[i+1] if labels else str(i+1)
            t1 = sorted_thresholds[i]
            t2 = sorted_thresholds[i+1]
            example_val = (t1 + t2) // 2
            explanation_data.append({
                'Class': i+1,
                'Class_Label': class_label,
                'Condition': f'{t1} < value <= {t2}',
                'Boundary': f'({t1}, {t2}]',
                'Example_Values': f'[{t1+1}, {example_val}, {t2}]'
            })
        
        # Last bin: value > last threshold
        class_label = labels[-1] if labels else str(len(sorted_thresholds))
        last_threshold = sorted_thresholds[-1]
        explanation_data.append({
            'Class': len(sorted_thresholds),
            'Class_Label': class_label,
            'Condition': f'value > {last_threshold}',
            'Boundary': f'({last_threshold}, +∞)',
            'Example_Values': f'[{last_threshold+1}, {last_threshold*1.5:.0f}, {last_threshold*2:.0f}]'
        })
    
    elif strategy == 'quantile':
        if len(thresholds) != 1:
            raise ValueError("Quantile strategy requires exactly one value: number of bins")
        
        n_bins = thresholds[0]
        
        if data_sample is not None:
            # Calculate actual quantile boundaries from data
            is_series = isinstance(data_sample, pd.Series)
            series = data_sample if is_series else pd.Series(data_sample)
            valid_data = series.dropna()
            
            quantile_values = []
            for i in range(n_bins + 1):
                q = i / n_bins
                quantile_values.append(valid_data.quantile(q))
            
            for i in range(n_bins):
                class_label = labels[i] if labels else str(i)
                lower = quantile_values[i]
                upper = quantile_values[i+1]
                
                if i == 0:
                    condition = f'value <= {upper:.2f}'
                elif i == n_bins - 1:
                    condition = f'value > {lower:.2f}'
                else:
                    condition = f'{lower:.2f} < value <= {upper:.2f}'
                
                explanation_data.append({
                    'Class': i,
                    'Class_Label': class_label,
                    'Condition': condition,
                    'Boundary': f'[{lower:.2f}, {upper:.2f}]',
                    'Example_Values': f'≈{(lower + upper)/2:.2f}'
                })
        else:
            # Generic explanation without actual data
            for i in range(n_bins):
                class_label = labels[i] if labels else str(i)
                explanation_data.append({
                    'Class': i,
                    'Class_Label': class_label,
                    'Condition': f'Quantile bin {i+1} of {n_bins}',
                    'Boundary': '(approx equal-frequency)',
                    'Example_Values': '(data-dependent)'
                })
    
    df = pd.DataFrame(explanation_data)
    return df
