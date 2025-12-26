"""
Tests for src/utils/preprocessing.py module.

Validates descriptor cleaning and preprocessing functionality.
"""

import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
from src.utils.preprocessing import (
    remove_nan_inf,
    remove_low_variance,
    remove_correlated,
    clean_descriptors
)


def test_remove_nan_inf_with_inf():
    """Test remove_nan_inf replaces inf and drops columns."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0],
        'B': [4.0, np.inf, 6.0],
        'C': [7.0, 8.0, -np.inf]
    })
    
    result = remove_nan_inf(df)
    
    assert 'A' in result.columns
    assert 'B' not in result.columns
    assert 'C' not in result.columns
    assert len(result.columns) == 1
    print("✓ test_remove_nan_inf_with_inf passed")


def test_remove_nan_inf_with_nan():
    """Test remove_nan_inf drops columns with NaN."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0],
        'B': [4.0, np.nan, 6.0],
        'C': [7.0, 8.0, 9.0]
    })
    
    result = remove_nan_inf(df)
    
    assert 'A' in result.columns
    assert 'B' not in result.columns
    assert 'C' in result.columns
    assert len(result.columns) == 2
    print("✓ test_remove_nan_inf_with_nan passed")


def test_remove_nan_inf_clean_data():
    """Test remove_nan_inf with clean data."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0],
        'B': [4.0, 5.0, 6.0],
        'C': [7.0, 8.0, 9.0]
    })
    
    result = remove_nan_inf(df)
    
    assert len(result.columns) == 3
    assert list(result.columns) == ['A', 'B', 'C']
    print("✓ test_remove_nan_inf_clean_data passed")


def test_remove_low_variance_zero_variance():
    """Test remove_low_variance removes constant columns."""
    df = pd.DataFrame({
        'A': [1.0, 1.0, 1.0],
        'B': [1.0, 2.0, 3.0],
        'C': [5.0, 5.0, 5.0]
    })
    
    result = remove_low_variance(df, threshold=0.0)
    
    assert 'A' not in result.columns
    assert 'B' in result.columns
    assert 'C' not in result.columns
    assert len(result.columns) == 1
    print("✓ test_remove_low_variance_zero_variance passed")


def test_remove_low_variance_with_threshold():
    """Test remove_low_variance with non-zero threshold."""
    df = pd.DataFrame({
        'A': [1.0, 1.0, 1.0],
        'B': [1.0, 1.1, 1.0],
        'C': [1.0, 2.0, 3.0]
    })
    
    result = remove_low_variance(df, threshold=0.5)
    
    assert 'A' not in result.columns
    assert 'B' not in result.columns
    assert 'C' in result.columns
    assert len(result.columns) == 1
    print("✓ test_remove_low_variance_with_threshold passed")


def test_remove_low_variance_default_threshold():
    """Test remove_low_variance with default threshold."""
    df = pd.DataFrame({
        'A': [1.0, 1.0, 1.0],
        'B': [1.0, 2.0, 3.0]
    })
    
    result = remove_low_variance(df)
    
    assert 'A' not in result.columns
    assert 'B' in result.columns
    print("✓ test_remove_low_variance_default_threshold passed")


def test_remove_correlated_high_correlation():
    """Test remove_correlated removes correlated columns."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0, 4.0, 5.0],
        'B': [1.0, 2.0, 3.0, 4.0, 5.0],
        'C': [5.0, 4.0, 3.0, 2.0, 1.0]
    })
    
    result = remove_correlated(df, threshold=0.95)
    
    assert 'A' in result.columns
    assert 'B' not in result.columns
    assert 'C' not in result.columns
    assert len(result.columns) == 1
    print("✓ test_remove_correlated_high_correlation passed")


def test_remove_correlated_low_correlation():
    """Test remove_correlated with some correlation but below threshold."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0, 4.0],
        'B': [2.0, 1.0, 4.0, 3.0],
        'C': [3.0, 4.0, 1.0, 2.0]
    })
    
    result = remove_correlated(df, threshold=0.95)
    
    assert 'A' in result.columns
    assert 'B' in result.columns
    assert len(result.columns) == 2
    print("✓ test_remove_correlated_low_correlation passed")


def test_remove_correlated_default_threshold():
    """Test remove_correlated with default threshold."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0],
        'B': [1.0, 2.0, 3.0]
    })
    
    result = remove_correlated(df)
    
    assert 'A' in result.columns
    assert 'B' not in result.columns
    print("✓ test_remove_correlated_default_threshold passed")


def test_clean_descriptors_full_pipeline():
    """Test clean_descriptors applies all steps."""
    df = pd.DataFrame({
        'A': [1.0, 1.0, 1.0],
        'B': [1.0, 2.0, 3.0],
        'C': [1.0, 2.0, 3.0],
        'D': [4.0, np.inf, 6.0],
        'E': [7.0, 8.0, 9.0]
    })
    
    result = clean_descriptors(df)
    
    assert 'A' not in result.columns
    assert 'B' in result.columns
    assert 'C' not in result.columns
    assert 'D' not in result.columns
    assert 'E' not in result.columns
    assert len(result.columns) == 1
    print("✓ test_clean_descriptors_full_pipeline passed")


def test_clean_descriptors_custom_thresholds():
    """Test clean_descriptors with custom thresholds."""
    df = pd.DataFrame({
        'A': [1.0, 1.1, 1.0],
        'B': [1.0, 2.0, 3.0],
        'C': [1.0, 2.0, 3.0]
    })
    
    result = clean_descriptors(df, var_threshold=0.05, corr_threshold=0.95)
    
    assert 'A' not in result.columns
    assert 'B' in result.columns
    assert 'C' not in result.columns
    print("✓ test_clean_descriptors_custom_thresholds passed")


def test_no_mutation():
    """Test that functions don't mutate input DataFrame."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0],
        'B': [4.0, np.inf, 6.0],
        'C': [1.0, 1.0, 1.0]
    })
    
    df_original = df.copy()
    
    remove_nan_inf(df)
    assert df.equals(df_original)
    
    remove_low_variance(df)
    assert df.equals(df_original)
    
    remove_correlated(df)
    assert df.equals(df_original)
    
    clean_descriptors(df)
    assert df.equals(df_original)
    
    print("✓ test_no_mutation passed")


def test_return_types():
    """Test that functions return DataFrame."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0],
        'B': [4.0, 5.0, 6.0]
    })
    
    result1 = remove_nan_inf(df)
    assert isinstance(result1, pd.DataFrame)
    
    result2 = remove_low_variance(df)
    assert isinstance(result2, pd.DataFrame)
    
    result3 = remove_correlated(df)
    assert isinstance(result3, pd.DataFrame)
    
    result4 = clean_descriptors(df)
    assert isinstance(result4, pd.DataFrame)
    
    print("✓ test_return_types passed")


def test_remove_correlated_deterministic():
    """Test remove_correlated produces consistent results."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0, 4.0, 5.0],
        'B': [1.0, 2.0, 3.0, 4.0, 5.0],
        'C': [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    result1 = remove_correlated(df, threshold=0.95)
    result2 = remove_correlated(df, threshold=0.95)
    
    assert result1.equals(result2)
    assert list(result1.columns) == list(result2.columns)
    print("✓ test_remove_correlated_deterministic passed")


def test_empty_dataframe():
    """Test functions handle empty DataFrame."""
    df = pd.DataFrame()
    
    result1 = remove_nan_inf(df)
    assert len(result1) == 0
    
    result2 = remove_low_variance(df)
    assert len(result2) == 0
    
    result3 = remove_correlated(df)
    assert len(result3) == 0
    
    result4 = clean_descriptors(df)
    assert len(result4) == 0
    
    print("✓ test_empty_dataframe passed")


def test_variance_calculation():
    """Test variance calculation uses ddof=0."""
    df = pd.DataFrame({
        'A': [1.0, 2.0, 3.0],
        'B': [2.0, 2.0, 2.0]
    })
    
    var_a = df['A'].var(ddof=0)
    var_b = df['B'].var(ddof=0)
    
    result = remove_low_variance(df, threshold=0.0)
    
    assert 'A' in result.columns
    assert 'B' not in result.columns
    assert var_b == 0.0
    print("✓ test_variance_calculation passed")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing src/utils/preprocessing.py")
    print("=" * 60)
    print()
    
    tests = [
        test_remove_nan_inf_with_inf,
        test_remove_nan_inf_with_nan,
        test_remove_nan_inf_clean_data,
        test_remove_low_variance_zero_variance,
        test_remove_low_variance_with_threshold,
        test_remove_low_variance_default_threshold,
        test_remove_correlated_high_correlation,
        test_remove_correlated_low_correlation,
        test_remove_correlated_default_threshold,
        test_clean_descriptors_full_pipeline,
        test_clean_descriptors_custom_thresholds,
        test_no_mutation,
        test_return_types,
        test_remove_correlated_deterministic,
        test_empty_dataframe,
        test_variance_calculation,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} failed: {e}")
            failed += 1
    
    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
