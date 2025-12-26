"""
Tests for src/utils/splitting.py module.

Validates dataset splitting strategies for QSAR/QSPR modeling.
"""

import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
from rdkit import Chem
from src.utils.splitting import stratified_split, scaffold_split, combined_split


def create_test_molecules(smiles_list):
    """Helper to create RDKit mol objects from SMILES."""
    return [Chem.MolFromSmiles(s) for s in smiles_list]


def test_stratified_split_basic():
    """Test stratified_split returns correct split sizes."""
    df = pd.DataFrame({
        'target': np.linspace(0, 100, 100)
    })
    
    train_idx, test_idx = stratified_split(df, 'target', test_size=0.2)
    
    assert len(train_idx) == 80
    assert len(test_idx) == 20
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(test_idx) == 100
    print("✓ test_stratified_split_basic passed")


def test_stratified_split_preserves_indices():
    """Test stratified_split preserves original DataFrame indices."""
    df = pd.DataFrame({
        'target': np.linspace(0, 100, 50)
    }, index=range(100, 150))
    
    train_idx, test_idx = stratified_split(df, 'target', test_size=0.2)
    
    assert all(idx in df.index for idx in train_idx)
    assert all(idx in df.index for idx in test_idx)
    assert isinstance(train_idx, pd.Index)
    assert isinstance(test_idx, pd.Index)
    print("✓ test_stratified_split_preserves_indices passed")


def test_stratified_split_drops_missing():
    """Test stratified_split drops rows with missing target."""
    df = pd.DataFrame({
        'target': [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] * 10
    })
    
    train_idx, test_idx = stratified_split(df, 'target', test_size=0.2, n_bins=5)
    
    assert len(train_idx) + len(test_idx) == 90
    assert 2 not in train_idx
    assert 2 not in test_idx
    print("✓ test_stratified_split_drops_missing passed")


def test_stratified_split_deterministic():
    """Test stratified_split is deterministic with same random_state."""
    df = pd.DataFrame({
        'target': np.linspace(0, 100, 100)
    })
    
    train_idx1, test_idx1 = stratified_split(df, 'target', random_state=42)
    train_idx2, test_idx2 = stratified_split(df, 'target', random_state=42)
    
    assert train_idx1.equals(train_idx2)
    assert test_idx1.equals(test_idx2)
    print("✓ test_stratified_split_deterministic passed")


def test_stratified_split_different_random_state():
    """Test stratified_split gives different results with different random_state."""
    df = pd.DataFrame({
        'target': np.linspace(0, 100, 100)
    })
    
    train_idx1, test_idx1 = stratified_split(df, 'target', random_state=42)
    train_idx2, test_idx2 = stratified_split(df, 'target', random_state=123)
    
    assert not train_idx1.equals(train_idx2)
    print("✓ test_stratified_split_different_random_state passed")


def test_stratified_split_custom_bins():
    """Test stratified_split with custom number of bins."""
    df = pd.DataFrame({
        'target': np.linspace(0, 100, 100)
    })
    
    train_idx, test_idx = stratified_split(df, 'target', n_bins=5)
    
    assert len(train_idx) == 80
    assert len(test_idx) == 20
    print("✓ test_stratified_split_custom_bins passed")


def test_stratified_split_invalid_target_col():
    """Test stratified_split raises error for invalid target column."""
    df = pd.DataFrame({
        'target': np.linspace(0, 100, 100)
    })
    
    try:
        stratified_split(df, 'nonexistent_col')
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "not found" in str(e)
        print("✓ test_stratified_split_invalid_target_col passed")


def test_stratified_split_invalid_test_size():
    """Test stratified_split raises error for invalid test_size."""
    df = pd.DataFrame({
        'target': np.linspace(0, 100, 100)
    })
    
    try:
        stratified_split(df, 'target', test_size=1.5)
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "between 0 and 1" in str(e)
        print("✓ test_stratified_split_invalid_test_size passed")


def test_stratified_split_all_missing():
    """Test stratified_split raises error when all targets are missing."""
    df = pd.DataFrame({
        'target': [np.nan, np.nan, np.nan]
    })
    
    try:
        stratified_split(df, 'target')
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "No valid rows" in str(e)
        print("✓ test_stratified_split_all_missing passed")


def test_scaffold_split_basic():
    """Test scaffold_split returns correct split sizes."""
    smiles = ['CCO', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC'] * 20
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({'mol': mols})
    
    train_idx, test_idx = scaffold_split(df, 'mol', test_size=0.2)
    
    assert len(train_idx) + len(test_idx) == 100
    assert len(set(train_idx) & set(test_idx)) == 0
    assert isinstance(train_idx, pd.Index)
    assert isinstance(test_idx, pd.Index)
    print("✓ test_scaffold_split_basic passed")


def test_scaffold_split_preserves_indices():
    """Test scaffold_split preserves original DataFrame indices."""
    smiles = ['CCO', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC'] * 10
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({'mol': mols}, index=range(200, 250))
    
    train_idx, test_idx = scaffold_split(df, 'mol', test_size=0.2)
    
    assert all(idx in df.index for idx in train_idx)
    assert all(idx in df.index for idx in test_idx)
    print("✓ test_scaffold_split_preserves_indices passed")


def test_scaffold_split_same_scaffold_same_set():
    """Test scaffold_split keeps molecules with same scaffold together."""
    smiles = ['c1ccccc1', 'c1ccccc1C', 'c1ccccc1CC', 'CCCCCC', 'CCCCCCC']
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({'mol': mols})
    
    train_idx, test_idx = scaffold_split(df, 'mol', test_size=0.2)
    
    benzene_indices = [0, 1, 2]
    
    if 0 in train_idx:
        assert 1 in train_idx
        assert 2 in train_idx
    else:
        assert 1 in test_idx
        assert 2 in test_idx
    print("✓ test_scaffold_split_same_scaffold_same_set passed")


def test_scaffold_split_deterministic():
    """Test scaffold_split is deterministic with same random_state."""
    smiles = ['CCO', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC'] * 20
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({'mol': mols})
    
    train_idx1, test_idx1 = scaffold_split(df, 'mol', random_state=42)
    train_idx2, test_idx2 = scaffold_split(df, 'mol', random_state=42)
    
    assert train_idx1.equals(train_idx2)
    assert test_idx1.equals(test_idx2)
    print("✓ test_scaffold_split_deterministic passed")


def test_scaffold_split_invalid_mol_col():
    """Test scaffold_split raises error for invalid molecule column."""
    df = pd.DataFrame({'mol': [1, 2, 3]})
    
    try:
        scaffold_split(df, 'nonexistent_col')
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "not found" in str(e)
        print("✓ test_scaffold_split_invalid_mol_col passed")


def test_scaffold_split_handles_invalid_mols():
    """Test scaffold_split handles invalid molecules gracefully."""
    smiles = ['CCO', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC'] * 10
    mols = create_test_molecules(smiles)
    mols[5] = None
    
    df = pd.DataFrame({'mol': mols})
    
    train_idx, test_idx = scaffold_split(df, 'mol', test_size=0.2)
    
    assert len(train_idx) + len(test_idx) == 50
    print("✓ test_scaffold_split_handles_invalid_mols passed")


def test_combined_split_basic():
    """Test combined_split returns correct split sizes."""
    smiles = ['CCO', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC'] * 20
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({
        'mol': mols,
        'target': np.linspace(0, 100, 100)
    })
    
    train_idx, test_idx = combined_split(df, 'target', 'mol', test_size=0.2)
    
    assert len(train_idx) + len(test_idx) == 100
    assert len(set(train_idx) & set(test_idx)) == 0
    assert isinstance(train_idx, pd.Index)
    assert isinstance(test_idx, pd.Index)
    print("✓ test_combined_split_basic passed")


def test_combined_split_preserves_indices():
    """Test combined_split preserves original DataFrame indices."""
    smiles = ['CCO', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC'] * 10
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({
        'mol': mols,
        'target': np.linspace(0, 100, 50)
    }, index=range(300, 350))
    
    train_idx, test_idx = combined_split(df, 'target', 'mol', test_size=0.2)
    
    assert all(idx in df.index for idx in train_idx)
    assert all(idx in df.index for idx in test_idx)
    print("✓ test_combined_split_preserves_indices passed")


def test_combined_split_scaffold_separation():
    """Test combined_split maintains scaffold separation."""
    smiles = ['c1ccccc1', 'c1ccccc1C', 'c1ccccc1CC', 'CCCCCC', 'CCCCCCC']
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({
        'mol': mols,
        'target': [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    train_idx, test_idx = combined_split(df, 'target', 'mol', test_size=0.2)
    
    benzene_indices = [0, 1, 2]
    
    if 0 in train_idx:
        assert 1 in train_idx
        assert 2 in train_idx
    else:
        assert 1 in test_idx
        assert 2 in test_idx
    print("✓ test_combined_split_scaffold_separation passed")


def test_combined_split_deterministic():
    """Test combined_split is deterministic with same random_state."""
    smiles = ['CCO', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC'] * 20
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({
        'mol': mols,
        'target': np.linspace(0, 100, 100)
    })
    
    train_idx1, test_idx1 = combined_split(df, 'target', 'mol', random_state=42)
    train_idx2, test_idx2 = combined_split(df, 'target', 'mol', random_state=42)
    
    assert train_idx1.equals(train_idx2)
    assert test_idx1.equals(test_idx2)
    print("✓ test_combined_split_deterministic passed")


def test_return_types():
    """Test that all functions return pd.Index tuples."""
    smiles = ['CCO', 'CCC', 'CCCC'] * 10
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({
        'mol': mols,
        'target': np.linspace(0, 100, 30)
    })
    
    train_idx1, test_idx1 = stratified_split(df, 'target', n_bins=5)
    assert isinstance(train_idx1, pd.Index)
    assert isinstance(test_idx1, pd.Index)
    
    train_idx2, test_idx2 = scaffold_split(df, 'mol')
    assert isinstance(train_idx2, pd.Index)
    assert isinstance(test_idx2, pd.Index)
    
    train_idx3, test_idx3 = combined_split(df, 'target', 'mol')
    assert isinstance(train_idx3, pd.Index)
    assert isinstance(test_idx3, pd.Index)
    
    print("✓ test_return_types passed")


def test_no_overlap():
    """Test that train and test sets have no overlap."""
    smiles = ['CCO', 'CCC', 'CCCC'] * 10
    mols = create_test_molecules(smiles)
    
    df = pd.DataFrame({
        'mol': mols,
        'target': np.linspace(0, 100, 30)
    })
    
    train_idx1, test_idx1 = stratified_split(df, 'target', n_bins=5)
    assert len(set(train_idx1) & set(test_idx1)) == 0
    
    train_idx2, test_idx2 = scaffold_split(df, 'mol')
    assert len(set(train_idx2) & set(test_idx2)) == 0
    
    train_idx3, test_idx3 = combined_split(df, 'target', 'mol')
    assert len(set(train_idx3) & set(test_idx3)) == 0
    
    print("✓ test_no_overlap passed")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing src/utils/splitting.py")
    print("=" * 60)
    print()
    
    tests = [
        test_stratified_split_basic,
        test_stratified_split_preserves_indices,
        test_stratified_split_drops_missing,
        test_stratified_split_deterministic,
        test_stratified_split_different_random_state,
        test_stratified_split_custom_bins,
        test_stratified_split_invalid_target_col,
        test_stratified_split_invalid_test_size,
        test_stratified_split_all_missing,
        test_scaffold_split_basic,
        test_scaffold_split_preserves_indices,
        test_scaffold_split_same_scaffold_same_set,
        test_scaffold_split_deterministic,
        test_scaffold_split_invalid_mol_col,
        test_scaffold_split_handles_invalid_mols,
        test_combined_split_basic,
        test_combined_split_preserves_indices,
        test_combined_split_scaffold_separation,
        test_combined_split_deterministic,
        test_return_types,
        test_no_overlap,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} failed: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
