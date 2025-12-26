"""
Tests for src/utils/dataset_info.py module.

Validates the basic dataset inspection functionality.
"""

import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
from src.utils.dataset_info import configure_columns, basic_counts, target_summary


def test_configure_columns_valid():
    """Test configure_columns with valid input."""
    df = pd.DataFrame({
        'SMILES': ['CCO', 'CC', 'CCC'],
        'Activity': [1.0, 2.0, 3.0],
        'Extra1': [10, 20, 30],
        'Extra2': ['a', 'b', 'c']
    })
    
    result = configure_columns(df, 'SMILES', 'Activity')
    
    assert result['smiles_col'] == 'SMILES'
    assert result['target_col'] == 'Activity'
    assert set(result['extra_cols']) == {'Extra1', 'Extra2'}
    print("✓ test_configure_columns_valid passed")


def test_configure_columns_missing_smiles():
    """Test configure_columns with missing SMILES column."""
    df = pd.DataFrame({
        'Activity': [1.0, 2.0, 3.0]
    })
    
    try:
        configure_columns(df, 'SMILES', 'Activity')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'SMILES' in str(e)
        print("✓ test_configure_columns_missing_smiles passed")


def test_configure_columns_missing_target():
    """Test configure_columns with missing target column."""
    df = pd.DataFrame({
        'SMILES': ['CCO', 'CC', 'CCC']
    })
    
    try:
        configure_columns(df, 'SMILES', 'Activity')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'Activity' in str(e)
        print("✓ test_configure_columns_missing_target passed")


def test_basic_counts_complete_data():
    """Test basic_counts with complete data."""
    df = pd.DataFrame({
        'SMILES': ['CCO', 'CC', 'CCC', 'CCO'],
        'Activity': [1.0, 2.0, 3.0, 4.0]
    })
    
    result = basic_counts(df, 'SMILES', 'Activity')
    
    assert result['total_rows'] == 4
    assert result['missing_smiles'] == 0
    assert result['missing_target'] == 0
    assert result['unique_smiles'] == 3
    print("✓ test_basic_counts_complete_data passed")


def test_basic_counts_with_missing():
    """Test basic_counts with missing values."""
    df = pd.DataFrame({
        'SMILES': ['CCO', None, 'CCC', 'CCO', None],
        'Activity': [1.0, 2.0, None, 4.0, 5.0]
    })
    
    result = basic_counts(df, 'SMILES', 'Activity')
    
    assert result['total_rows'] == 5
    assert result['missing_smiles'] == 2
    assert result['missing_target'] == 1
    assert result['unique_smiles'] == 2
    print("✓ test_basic_counts_with_missing passed")


def test_basic_counts_missing_column():
    """Test basic_counts with missing column."""
    df = pd.DataFrame({
        'SMILES': ['CCO', 'CC']
    })
    
    try:
        basic_counts(df, 'SMILES', 'Activity')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'Activity' in str(e)
        print("✓ test_basic_counts_missing_column passed")


def test_target_summary_numeric():
    """Test target_summary with numeric target."""
    df = pd.DataFrame({
        'Activity': [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    result = target_summary(df, 'Activity')
    
    assert result['min'] == 1.0
    assert result['max'] == 5.0
    assert result['mean'] == 3.0
    assert result['median'] == 3.0
    print("✓ test_target_summary_numeric passed")


def test_target_summary_numeric_with_missing():
    """Test target_summary with numeric target and missing values."""
    df = pd.DataFrame({
        'Activity': [1.0, None, 3.0, None, 5.0]
    })
    
    result = target_summary(df, 'Activity')
    
    assert result['min'] == 1.0
    assert result['max'] == 5.0
    assert result['mean'] == 3.0
    assert result['median'] == 3.0
    print("✓ test_target_summary_numeric_with_missing passed")


def test_target_summary_categorical():
    """Test target_summary with categorical target."""
    df = pd.DataFrame({
        'Class': ['A', 'B', 'A', 'C', 'A', 'B']
    })
    
    result = target_summary(df, 'Class')
    
    assert result['A'] == 3
    assert result['B'] == 2
    assert result['C'] == 1
    print("✓ test_target_summary_categorical passed")


def test_target_summary_missing_column():
    """Test target_summary with missing column."""
    df = pd.DataFrame({
        'Activity': [1.0, 2.0]
    })
    
    try:
        target_summary(df, 'Class')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'Class' in str(e)
        print("✓ test_target_summary_missing_column passed")


def test_target_summary_empty_column():
    """Test target_summary with empty column."""
    df = pd.DataFrame({
        'Activity': [None, None, None]
    })
    
    try:
        target_summary(df, 'Activity')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'empty' in str(e).lower()
        print("✓ test_target_summary_empty_column passed")


def test_no_mutation():
    """Test that functions don't mutate input DataFrame."""
    df = pd.DataFrame({
        'SMILES': ['CCO', 'CC', 'CCC'],
        'Activity': [1.0, 2.0, 3.0]
    })
    
    df_original = df.copy()
    
    configure_columns(df, 'SMILES', 'Activity')
    assert df.equals(df_original)
    
    basic_counts(df, 'SMILES', 'Activity')
    assert df.equals(df_original)
    
    target_summary(df, 'Activity')
    assert df.equals(df_original)
    
    print("✓ test_no_mutation passed")


def test_return_types():
    """Test that functions return correct types."""
    df = pd.DataFrame({
        'SMILES': ['CCO', 'CC'],
        'Activity': [1.0, 2.0]
    })
    
    config = configure_columns(df, 'SMILES', 'Activity')
    assert isinstance(config, dict)
    assert isinstance(config['smiles_col'], str)
    assert isinstance(config['target_col'], str)
    assert isinstance(config['extra_cols'], list)
    
    counts = basic_counts(df, 'SMILES', 'Activity')
    assert isinstance(counts, dict)
    assert isinstance(counts['total_rows'], int)
    assert isinstance(counts['missing_smiles'], int)
    assert isinstance(counts['missing_target'], int)
    assert isinstance(counts['unique_smiles'], int)
    
    summary = target_summary(df, 'Activity')
    assert isinstance(summary, dict)
    assert isinstance(summary['min'], float)
    assert isinstance(summary['max'], float)
    assert isinstance(summary['mean'], float)
    assert isinstance(summary['median'], float)
    
    print("✓ test_return_types passed")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing src/utils/dataset_info.py")
    print("=" * 60)
    print()
    
    tests = [
        test_configure_columns_valid,
        test_configure_columns_missing_smiles,
        test_configure_columns_missing_target,
        test_basic_counts_complete_data,
        test_basic_counts_with_missing,
        test_basic_counts_missing_column,
        test_target_summary_numeric,
        test_target_summary_numeric_with_missing,
        test_target_summary_categorical,
        test_target_summary_missing_column,
        test_target_summary_empty_column,
        test_no_mutation,
        test_return_types,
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
