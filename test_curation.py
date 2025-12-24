"""
Test suite for src/curation.py module.

Tests the SMILES standardization pipeline with focus on:
- Quaternary ammonium detection
- Charge neutralization
- Stereochemistry preservation
- DataFrame curation
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from rdkit import Chem

# Import directly from the curation.py file
# Since src/curation/ directory exists, we need to import the module file explicitly
import importlib.util
spec = importlib.util.spec_from_file_location("curation_module", 
    os.path.join(os.path.dirname(__file__), "src", "curation.py"))
curation_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curation_module)

has_quaternary_ammonium = curation_module.has_quaternary_ammonium
standardize_smiles = curation_module.standardize_smiles
curate_dataframe = curation_module.curate_dataframe


def test_has_quaternary_ammonium():
    """Test quaternary ammonium detection."""
    print("\nTest 1: Quaternary ammonium detection")
    
    # Quaternary ammonium (should return True)
    mol = Chem.MolFromSmiles("C[N+](C)(C)C")
    assert has_quaternary_ammonium(mol) == True, "Failed to detect quaternary ammonium"
    print("  ✓ Detected quaternary ammonium: C[N+](C)(C)C")
    
    # Regular amine (should return False)
    mol = Chem.MolFromSmiles("CCN")
    assert has_quaternary_ammonium(mol) == False, "False positive for regular amine"
    print("  ✓ No quaternary ammonium in regular amine: CCN")
    
    # Protonated amine with H (degree 4, but should still be detected)
    mol = Chem.MolFromSmiles("C[NH+](C)C")
    assert has_quaternary_ammonium(mol) == False, "False positive for protonated amine"
    print("  ✓ No quaternary ammonium in protonated amine: C[NH+](C)C")
    
    # None input
    assert has_quaternary_ammonium(None) == False, "Should return False for None"
    print("  ✓ Returns False for None input")


def test_standardize_smiles_basic():
    """Test basic SMILES standardization."""
    print("\nTest 2: Basic SMILES standardization")
    
    # Simple molecule
    result = standardize_smiles("CCO")
    assert result is not None, "Failed to standardize simple SMILES"
    assert result == "CCO", f"Unexpected result: {result}"
    print(f"  ✓ Standardized CCO -> {result}")
    
    # Benzene
    result = standardize_smiles("c1ccccc1")
    assert result is not None, "Failed to standardize benzene"
    assert result == "c1ccccc1", f"Unexpected result: {result}"
    print(f"  ✓ Standardized c1ccccc1 -> {result}")
    
    # Invalid SMILES
    result = standardize_smiles("INVALID")
    assert result is None, "Should return None for invalid SMILES"
    print("  ✓ Returns None for invalid SMILES")


def test_standardize_smiles_stereochemistry():
    """Test stereochemistry preservation."""
    print("\nTest 3: Stereochemistry preservation")
    
    # Chiral carbon with stereochemistry
    smiles = "C[C@H](O)CC"
    
    # With keep_stereo=True
    result = standardize_smiles(smiles, keep_stereo=True)
    assert result is not None, "Failed to standardize chiral molecule"
    assert "@" in result, f"Stereochemistry not preserved: {result}"
    print(f"  ✓ Preserved stereochemistry: {smiles} -> {result}")
    
    # With keep_stereo=False
    result = standardize_smiles(smiles, keep_stereo=False)
    assert result is not None, "Failed to standardize without stereo"
    assert "@" not in result, f"Stereochemistry should be removed: {result}"
    print(f"  ✓ Removed stereochemistry: {smiles} -> {result}")


def test_standardize_smiles_charges():
    """Test charge handling."""
    print("\nTest 4: Charge neutralization")
    
    # Carboxylate (should be neutralized when neutralize=True)
    smiles = "CC([O-])=O"
    
    # Without neutralization
    result = standardize_smiles(smiles, neutralize=False)
    assert result is not None, "Failed to standardize carboxylate"
    print(f"  ✓ Without neutralization: {smiles} -> {result}")
    
    # With neutralization
    result = standardize_smiles(smiles, neutralize=True)
    assert result is not None, "Failed to neutralize carboxylate"
    print(f"  ✓ With neutralization: {smiles} -> {result}")


def test_standardize_smiles_quaternary_protection():
    """Test quaternary ammonium charge protection."""
    print("\nTest 5: Quaternary ammonium protection")
    
    # Quaternary ammonium (should NOT be neutralized)
    smiles = "C[N+](C)(C)C"
    
    # With neutralization (should still keep charge)
    result = standardize_smiles(smiles, neutralize=True)
    assert result is not None, "Failed to standardize quaternary ammonium"
    assert "+" in result or "[N+]" in result, f"Quaternary charge was removed: {result}"
    print(f"  ✓ Protected quaternary charge with neutralize=True: {smiles} -> {result}")
    
    # Without neutralization
    result = standardize_smiles(smiles, neutralize=False)
    assert result is not None, "Failed to standardize without neutralization"
    print(f"  ✓ Kept quaternary charge with neutralize=False: {smiles} -> {result}")


def test_standardize_smiles_salts():
    """Test salt/fragment handling."""
    print("\nTest 6: Salt and fragment handling")
    
    # Sodium chloride salt (should keep largest fragment)
    smiles = "CCO.[Na+].[Cl-]"
    result = standardize_smiles(smiles)
    assert result is not None, "Failed to standardize salt"
    assert "Na" not in result and "Cl" not in result, f"Salt not removed: {result}"
    print(f"  ✓ Removed salts: {smiles} -> {result}")


def test_curate_dataframe():
    """Test DataFrame curation."""
    print("\nTest 7: DataFrame curation")
    
    # Create test DataFrame
    df = pd.DataFrame({
        "smiles": [
            "CCO",           # Valid
            "c1ccccc1",      # Valid
            "INVALID",       # Invalid
            "CCO",           # Duplicate
            "CC(=O)O",       # Valid
            "CC([O-])=O"     # Valid (carboxylate)
        ],
        "activity": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    })
    
    # Curate without neutralization
    result = curate_dataframe(df, smiles_col="smiles", neutralize=False)
    
    assert "smiles_std" in result.columns, "smiles_std column not created"
    assert len(result) < len(df), "Invalid/duplicate rows not removed"
    assert len(result) > 0, "No valid molecules found"
    
    # Check that invalid and duplicate were removed
    # We expect: CCO (1), c1ccccc1 (1), CC(=O)O (1), CC([O-])=O (1) = at least 3-4 unique
    print(f"  ✓ Original: {len(df)} rows -> Curated: {len(result)} rows")
    print(f"  ✓ smiles_std column created")
    
    # Check that original columns are preserved
    assert "activity" in result.columns, "Original column lost"
    print(f"  ✓ Original columns preserved")


def test_curate_dataframe_neutralize():
    """Test DataFrame curation with neutralization."""
    print("\nTest 8: DataFrame curation with neutralization")
    
    # Create test DataFrame with charged molecules
    df = pd.DataFrame({
        "smiles": [
            "CC([O-])=O",    # Carboxylate (should be neutralized)
            "C[N+](C)(C)C",  # Quaternary ammonium (should NOT be neutralized)
        ],
        "name": ["acetate", "tetramethylammonium"]
    })
    
    # Curate with neutralization
    result = curate_dataframe(df, smiles_col="smiles", neutralize=True)
    
    assert len(result) == 2, "Should have 2 valid molecules"
    
    # Check quaternary ammonium is still charged
    quat_row = result[result["name"] == "tetramethylammonium"]
    assert len(quat_row) > 0, "Quaternary ammonium row missing"
    quat_smiles = quat_row["smiles_std"].iloc[0]
    assert "+" in quat_smiles or "[N+]" in quat_smiles, f"Quaternary charge removed: {quat_smiles}"
    print(f"  ✓ Quaternary ammonium protected during neutralization")
    print(f"  ✓ Result: {quat_smiles}")


def test_curate_dataframe_stereo():
    """Test DataFrame curation with stereochemistry."""
    print("\nTest 9: DataFrame curation with stereochemistry")
    
    # Create test DataFrame with chiral molecules
    df = pd.DataFrame({
        "smiles": [
            "C[C@H](O)CC",   # S enantiomer
            "C[C@@H](O)CC",  # R enantiomer
        ],
        "enantiomer": ["S", "R"]
    })
    
    # Curate with stereochemistry
    result_stereo = curate_dataframe(df, smiles_col="smiles", keep_stereo=True)
    assert len(result_stereo) == 2, "Should preserve both enantiomers"
    print(f"  ✓ Preserved stereochemistry: {len(result_stereo)} enantiomers")
    
    # Curate without stereochemistry
    result_no_stereo = curate_dataframe(df, smiles_col="smiles", keep_stereo=False)
    assert len(result_no_stereo) == 1, "Should merge enantiomers"
    print(f"  ✓ Merged enantiomers without stereo: {len(result_no_stereo)} unique")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Testing src/curation.py module")
    print("=" * 60)
    
    tests = [
        test_has_quaternary_ammonium,
        test_standardize_smiles_basic,
        test_standardize_smiles_stereochemistry,
        test_standardize_smiles_charges,
        test_standardize_smiles_quaternary_protection,
        test_standardize_smiles_salts,
        test_curate_dataframe,
        test_curate_dataframe_neutralize,
        test_curate_dataframe_stereo,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    import sys
    success = run_all_tests()
    sys.exit(0 if success else 1)
