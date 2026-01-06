"""
Test script for discretize_endpoint function.

Validates the three strategies (binary, multiclass, quantile) and
demonstrates integration with pandas DataFrames.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add src to path for local testing (relative to script location)
script_dir = Path(__file__).parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root / 'src'))

from pharmatoxai.discretization import discretize_endpoint


def test_binary_strategy():
    """Test binary discretization with default and custom thresholds."""
    print("\n" + "="*60)
    print("TEST 1: Binary Strategy")
    print("="*60)
    
    # Test with array
    values = np.array([10, 25, 35, 50, 60])
    result = discretize_endpoint(values, strategy='binary', thresholds=[30])
    print(f"Input values: {values}")
    print(f"Binary discretization (threshold=30): {result}")
    assert list(result) == [0, 0, 1, 1, 1], "Binary array test failed"
    
    # Test with Series
    series = pd.Series([10, 25, 35, 50, 60], name='endpoint')
    result = discretize_endpoint(series, strategy='binary', thresholds=[30])
    print(f"Series result: {result.values}")
    assert isinstance(result, pd.Series), "Should return Series for Series input"
    
    # Test with labels
    result_labeled = discretize_endpoint(
        values, strategy='binary', thresholds=[30], labels=['Low', 'High']
    )
    print(f"With labels: {result_labeled}")
    assert list(result_labeled) == ['Low', 'Low', 'High', 'High', 'High'], "Labels test failed"
    
    print("✓ Binary strategy tests passed")


def test_multiclass_strategy():
    """Test multiclass discretization with multiple thresholds."""
    print("\n" + "="*60)
    print("TEST 2: Multiclass Strategy")
    print("="*60)
    
    values = np.array([10, 25, 35, 50, 75, 100])
    result = discretize_endpoint(values, strategy='multiclass', thresholds=[30, 60, 80])
    print(f"Input values: {values}")
    print(f"Multiclass discretization (thresholds=[30,60,80]): {result}")
    expected = [0, 0, 1, 1, 2, 3]
    assert list(result) == expected, f"Expected {expected}, got {list(result)}"
    
    # Test with labels
    result_labeled = discretize_endpoint(
        values, strategy='multiclass', thresholds=[30, 60, 80],
        labels=['Very Low', 'Low', 'Medium', 'High']
    )
    print(f"With labels: {result_labeled}")
    
    print("✓ Multiclass strategy tests passed")


def test_quantile_strategy():
    """Test quantile-based discretization."""
    print("\n" + "="*60)
    print("TEST 3: Quantile Strategy")
    print("="*60)
    
    # Create data with clear distribution
    np.random.seed(42)
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    
    # Test with 3 bins (tertiles)
    result = discretize_endpoint(values, strategy='quantile', thresholds=[3])
    print(f"Input values: {values}")
    print(f"Quantile discretization (3 bins): {result}")
    
    # Check that we have roughly equal counts in each bin
    unique, counts = np.unique(result[~np.isnan(result)], return_counts=True)
    print(f"Bin counts: {dict(zip(unique, counts))}")
    
    # Test with 4 bins (quartiles)
    result = discretize_endpoint(values, strategy='quantile', thresholds=[4])
    print(f"Quantile discretization (4 bins): {result}")
    
    print("✓ Quantile strategy tests passed")


def test_nan_handling():
    """Test that NaN values are preserved."""
    print("\n" + "="*60)
    print("TEST 4: NaN Handling")
    print("="*60)
    
    values = pd.Series([10, 25, np.nan, 50, 60, np.nan])
    result = discretize_endpoint(values, strategy='binary', thresholds=[30])
    print(f"Input with NaNs: {values.values}")
    print(f"Result: {result.values}")
    
    # Check that NaNs are preserved at same positions
    assert pd.isna(result.iloc[2]), "NaN at position 2 should be preserved"
    assert pd.isna(result.iloc[5]), "NaN at position 5 should be preserved"
    assert result.iloc[0] == 0, "Non-NaN values should be discretized"
    
    print("✓ NaN handling tests passed")


def test_dataframe_integration():
    """Test integration with pandas DataFrame."""
    print("\n" + "="*60)
    print("TEST 5: DataFrame Integration")
    print("="*60)
    
    # Create example pharmacokinetic data
    df = pd.DataFrame({
        'compound_id': ['A', 'B', 'C', 'D', 'E'],
        'clearance': [10.5, 25.3, 35.7, 48.2, 62.1],
        'half_life': [2.1, 4.5, 6.8, 8.2, 10.5],
        'bioavailability': [0.15, 0.35, 0.55, 0.75, 0.95]
    })
    
    print("Original DataFrame:")
    print(df)
    
    # Add binary classification for clearance
    df['clearance_class'] = discretize_endpoint(
        df['clearance'], 
        strategy='binary', 
        thresholds=[30],
        labels=['Low', 'High']
    )
    
    # Add multiclass classification for half-life
    df['halflife_class'] = discretize_endpoint(
        df['half_life'],
        strategy='multiclass',
        thresholds=[4, 7],
        labels=['Short', 'Medium', 'Long']
    )
    
    # Add quantile-based classification for bioavailability
    df['bioavail_class'] = discretize_endpoint(
        df['bioavailability'],
        strategy='quantile',
        thresholds=[3]
    )
    
    print("\nDataFrame with discretized columns:")
    print(df)
    
    # Verify columns were added
    assert 'clearance_class' in df.columns
    assert 'halflife_class' in df.columns
    assert 'bioavail_class' in df.columns
    
    print("✓ DataFrame integration tests passed")


def test_error_handling():
    """Test error handling for invalid inputs."""
    print("\n" + "="*60)
    print("TEST 6: Error Handling")
    print("="*60)
    
    values = np.array([10, 25, 35, 50])
    
    # Test invalid strategy
    try:
        discretize_endpoint(values, strategy='invalid')
        assert False, "Should raise ValueError for invalid strategy"
    except ValueError as e:
        print(f"✓ Caught expected error for invalid strategy: {e}")
    
    # Test wrong number of labels
    try:
        discretize_endpoint(values, strategy='binary', thresholds=[30], labels=['Low'])
        assert False, "Should raise ValueError for wrong number of labels"
    except ValueError as e:
        print(f"✓ Caught expected error for wrong label count: {e}")
    
    # Test multiclass without thresholds
    try:
        discretize_endpoint(values, strategy='multiclass')
        assert False, "Should raise ValueError for multiclass without thresholds"
    except ValueError as e:
        print(f"✓ Caught expected error for missing thresholds: {e}")
    
    # Test non-numeric data
    try:
        discretize_endpoint(['a', 'b', 'c'], strategy='binary', thresholds=[30])
        assert False, "Should raise ValueError for non-numeric data"
    except ValueError as e:
        print(f"✓ Caught expected error for non-numeric data: {e}")
    
    print("✓ Error handling tests passed")


def main():
    """Run all tests."""
    print("\n" + "#"*60)
    print("# Testing discretize_endpoint function")
    print("#"*60)
    
    test_binary_strategy()
    test_multiclass_strategy()
    test_quantile_strategy()
    test_nan_handling()
    test_dataframe_integration()
    test_error_handling()
    
    print("\n" + "#"*60)
    print("# ALL TESTS PASSED ✓")
    print("#"*60)


if __name__ == "__main__":
    main()
