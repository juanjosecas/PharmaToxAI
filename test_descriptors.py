"""
Tests for src/descriptors.py module.

Validates the descriptor calculation functionality with focus on:
- Correct descriptor computation
- Error handling
- DataFrame operations
- Mode selection
"""

import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
from rdkit import Chem
from src.descriptors import lipinski_descriptors, rdkit_2d_descriptors, compute_descriptors


def test_lipinski_descriptors_valid():
    """Test lipinski_descriptors with a valid molecule."""
    mol = Chem.MolFromSmiles('CCO')  # Ethanol
    
    result = lipinski_descriptors(mol)
    
    # Check all expected keys are present
    expected_keys = {'MolWt', 'MolLogP', 'NumHDonors', 'NumHAcceptors', 
                     'NumRotatableBonds', 'TPSA', 'RingCount'}
    assert set(result.keys()) == expected_keys, f"Keys mismatch: {result.keys()}"
    
    # Check types and reasonable values
    assert isinstance(result['MolWt'], (int, float))
    assert result['MolWt'] > 0
    assert isinstance(result['NumHDonors'], (int, float))
    assert result['NumHDonors'] >= 0
    
    print("✓ test_lipinski_descriptors_valid passed")


def test_lipinski_descriptors_none():
    """Test lipinski_descriptors raises ValueError for None."""
    try:
        lipinski_descriptors(None)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'None' in str(e)
        print("✓ test_lipinski_descriptors_none passed")


def test_lipinski_descriptors_values():
    """Test lipinski_descriptors computes correct values."""
    mol = Chem.MolFromSmiles('CCO')
    result = lipinski_descriptors(mol)
    
    # Ethanol should have specific properties
    assert abs(result['MolWt'] - 46.069) < 0.01
    assert result['NumHDonors'] == 1
    assert result['NumHAcceptors'] == 1
    assert result['NumRotatableBonds'] == 0
    assert result['RingCount'] == 0
    assert abs(result['TPSA'] - 20.23) < 0.01
    
    print("✓ test_lipinski_descriptors_values passed")


def test_lipinski_descriptors_complex_molecule():
    """Test lipinski_descriptors with a complex molecule."""
    mol = Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')  # Aspirin
    
    result = lipinski_descriptors(mol)
    
    # Check all keys present
    assert len(result) == 7
    assert result['NumHDonors'] >= 0
    assert result['NumHAcceptors'] >= 0
    assert result['RingCount'] > 0  # Aspirin has a ring
    
    print("✓ test_lipinski_descriptors_complex_molecule passed")


def test_rdkit_2d_descriptors_valid():
    """Test rdkit_2d_descriptors with a valid molecule."""
    mol = Chem.MolFromSmiles('CCO')
    
    result = rdkit_2d_descriptors(mol)
    
    # Should return many descriptors (217 in RDKit)
    assert len(result) > 200, f"Expected >200 descriptors, got {len(result)}"
    
    # Check that Lipinski descriptors are included
    lipinski_keys = {'MolWt', 'MolLogP', 'NumHDonors', 'NumHAcceptors', 
                     'NumRotatableBonds', 'TPSA', 'RingCount'}
    for key in lipinski_keys:
        assert key in result, f"Lipinski descriptor {key} missing"
    
    # All values should be numeric
    for key, value in result.items():
        assert isinstance(value, (int, float)), f"{key} is not numeric"
    
    print("✓ test_rdkit_2d_descriptors_valid passed")


def test_rdkit_2d_descriptors_none():
    """Test rdkit_2d_descriptors raises ValueError for None."""
    try:
        rdkit_2d_descriptors(None)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'None' in str(e)
        print("✓ test_rdkit_2d_descriptors_none passed")


def test_rdkit_2d_descriptors_consistency():
    """Test rdkit_2d_descriptors returns consistent results."""
    mol = Chem.MolFromSmiles('c1ccccc1')  # Benzene
    
    result1 = rdkit_2d_descriptors(mol)
    result2 = rdkit_2d_descriptors(mol)
    
    # Results should be identical
    assert result1.keys() == result2.keys()
    for key in result1:
        assert result1[key] == result2[key], f"Inconsistent value for {key}"
    
    print("✓ test_rdkit_2d_descriptors_consistency passed")


def test_compute_descriptors_lipinski_mode():
    """Test compute_descriptors with lipinski mode."""
    df = pd.DataFrame({
        'mol': [Chem.MolFromSmiles('CCO'), Chem.MolFromSmiles('CC(C)O')],
        'name': ['ethanol', 'isopropanol'],
        'value': [1.0, 2.0]
    })
    
    result = compute_descriptors(df, mol_col='mol', mode='lipinski')
    
    # Check original columns preserved
    assert 'name' in result.columns
    assert 'value' in result.columns
    assert 'mol' in result.columns
    
    # Check descriptor columns added
    assert 'MolWt' in result.columns
    assert 'MolLogP' in result.columns
    assert 'NumHDonors' in result.columns
    
    # Check number of columns
    assert len(result.columns) == 3 + 7  # 3 original + 7 Lipinski
    
    # Check index preserved
    assert list(result.index) == [0, 1]
    
    # Check values are numeric
    assert result['MolWt'].dtype in [np.float64, np.float32, np.int64]
    
    print("✓ test_compute_descriptors_lipinski_mode passed")


def test_compute_descriptors_rdkit_mode():
    """Test compute_descriptors with rdkit mode."""
    df = pd.DataFrame({
        'mol': [Chem.MolFromSmiles('CCO')],
        'id': [1]
    })
    
    result = compute_descriptors(df, mol_col='mol', mode='rdkit')
    
    # Should have many more columns
    assert len(result.columns) > 200  # Original + RDKit descriptors
    
    # Check original columns preserved
    assert 'id' in result.columns
    assert 'mol' in result.columns
    
    # Check descriptor columns added
    assert 'MolWt' in result.columns
    assert 'TPSA' in result.columns
    
    print("✓ test_compute_descriptors_rdkit_mode passed")


def test_compute_descriptors_invalid_mode():
    """Test compute_descriptors raises ValueError for invalid mode."""
    df = pd.DataFrame({
        'mol': [Chem.MolFromSmiles('CCO')]
    })
    
    try:
        compute_descriptors(df, mol_col='mol', mode='invalid')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'mode' in str(e).lower()
        print("✓ test_compute_descriptors_invalid_mode passed")


def test_compute_descriptors_missing_column():
    """Test compute_descriptors raises ValueError for missing column."""
    df = pd.DataFrame({
        'molecule': [Chem.MolFromSmiles('CCO')]
    })
    
    try:
        compute_descriptors(df, mol_col='mol', mode='lipinski')
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert 'mol' in str(e)
        print("✓ test_compute_descriptors_missing_column passed")


def test_compute_descriptors_preserves_index():
    """Test compute_descriptors preserves custom index."""
    df = pd.DataFrame({
        'mol': [Chem.MolFromSmiles('CCO'), Chem.MolFromSmiles('CC')],
    }, index=[10, 20])
    
    result = compute_descriptors(df, mol_col='mol', mode='lipinski')
    
    assert list(result.index) == [10, 20]
    
    print("✓ test_compute_descriptors_preserves_index passed")


def test_compute_descriptors_handles_none():
    """Test compute_descriptors handles None molecules gracefully."""
    df = pd.DataFrame({
        'mol': [Chem.MolFromSmiles('CCO'), None, Chem.MolFromSmiles('CC')],
        'id': [1, 2, 3]
    })
    
    result = compute_descriptors(df, mol_col='mol', mode='lipinski')
    
    # Should return DataFrame with all rows
    assert len(result) == 3
    
    # Row with None should have NaN descriptors
    assert pd.isna(result.loc[1, 'MolWt'])
    
    # Other rows should have valid descriptors
    assert not pd.isna(result.loc[0, 'MolWt'])
    assert not pd.isna(result.loc[2, 'MolWt'])
    
    print("✓ test_compute_descriptors_handles_none passed")


def test_lipinski_is_subset_of_rdkit():
    """Test that Lipinski descriptors are a subset of RDKit descriptors."""
    mol = Chem.MolFromSmiles('CCO')
    
    lipinski = lipinski_descriptors(mol)
    rdkit = rdkit_2d_descriptors(mol)
    
    # All Lipinski keys should be in RDKit
    for key in lipinski.keys():
        assert key in rdkit, f"Lipinski descriptor {key} not in RDKit descriptors"
    
    # Values should match
    for key in lipinski.keys():
        assert lipinski[key] == rdkit[key], f"Value mismatch for {key}"
    
    print("✓ test_lipinski_is_subset_of_rdkit passed")


def test_no_modification_of_input_df():
    """Test that compute_descriptors doesn't modify input DataFrame."""
    df = pd.DataFrame({
        'mol': [Chem.MolFromSmiles('CCO')],
        'value': [1.0]
    })
    
    original_columns = df.columns.tolist()
    original_shape = df.shape
    
    result = compute_descriptors(df, mol_col='mol', mode='lipinski')
    
    # Original DataFrame should be unchanged
    assert df.columns.tolist() == original_columns
    assert df.shape == original_shape
    
    # Result should be different
    assert result.shape != original_shape
    
    print("✓ test_no_modification_of_input_df passed")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing src/descriptors.py")
    print("=" * 60)
    
    tests = [
        test_lipinski_descriptors_valid,
        test_lipinski_descriptors_none,
        test_lipinski_descriptors_values,
        test_lipinski_descriptors_complex_molecule,
        test_rdkit_2d_descriptors_valid,
        test_rdkit_2d_descriptors_none,
        test_rdkit_2d_descriptors_consistency,
        test_compute_descriptors_lipinski_mode,
        test_compute_descriptors_rdkit_mode,
        test_compute_descriptors_invalid_mode,
        test_compute_descriptors_missing_column,
        test_compute_descriptors_preserves_index,
        test_compute_descriptors_handles_none,
        test_lipinski_is_subset_of_rdkit,
        test_no_modification_of_input_df,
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
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
