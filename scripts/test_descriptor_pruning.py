"""
Quick test of the suggest_descriptor_pruning function.
This test does not require pharmatoxai to be installed - it imports directly.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pdd

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pharmatoxai.evaluation import suggest_descriptor_pruning


def test_basic_functionality():
    """Test basic functionality with synthetic data."""
    
    print("\n" + "="*70)
    print("TEST: Basic Functionality")
    print("="*70)
    
    # Create synthetic data
    shap_df = pd.DataFrame({
        "feature": [f"desc_{i}" for i in range(10)],
        "MeanAbsSHAP": [0.45, 0.38, 0.31, 0.22, 0.18, 0.12, 0.08, 0.05, 0.02, 0.01],
    })
    
    importance_df = pd.DataFrame({
        "Feature": [f"desc_{i}" for i in range(10)],
        "Importance": [0.42, 0.35, 0.28, 0.20, 0.16, 0.10, 0.07, 0.04, 0.02, 0.01],
    })
    
    # Test with both metrics
    print("\n1. Testing with both SHAP and Importance metrics...")
    result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        method="percentile",
        percentile=25.0,
        verbose=False,
    )
    
    print("✓ Function executed successfully")
    print(f"  - Output shape: {result.shape}")
    print(f"  - Columns: {list(result.columns)}")
    print(f"  - Features to prune: {(result['Recommendation'] == 'PRUNE').sum()}")
    
    # Check output structure
    assert "Feature" in result.columns, "Missing 'Feature' column"
    assert "SHAP_Score" in result.columns, "Missing 'SHAP_Score' column"
    assert "Importance_Score" in result.columns, "Missing 'Importance_Score' column"
    assert "Combined_Score" in result.columns, "Missing 'Combined_Score' column"
    assert "Recommendation" in result.columns, "Missing 'Recommendation' column"
    print("✓ All expected columns present")
    
    # Check recommendations are valid
    valid_recs = {"KEEP", "PRUNE", "UNCERTAIN"}
    assert result["Recommendation"].isin(valid_recs).all(), "Invalid recommendations found"
    print("✓ All recommendations are valid")
    
    print("\nResult preview:")
    print(result.head(10).to_string(index=False))


def test_shap_only():
    """Test with only SHAP metric."""
    
    print("\n" + "="*70)
    print("TEST: SHAP Only")
    print("="*70)
    
    shap_df = pd.DataFrame({
        "feature": [f"desc_{i}" for i in range(5)],
        "MeanAbsSHAP": [0.5, 0.3, 0.15, 0.04, 0.01],
    })
    
    print("\nTesting with only SHAP metric...")
    result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=None,
        method="percentile",
        percentile=20.0,
        verbose=False,
    )
    
    print("✓ Function executed with SHAP only")
    print(f"  - Output shape: {result.shape}")
    print(f"  - Importance_Score all NaN: {result['Importance_Score'].isna().all()}")
    print(f"  - SHAP_Score has values: {result['SHAP_Score'].notna().all()}")


def test_importance_only():
    """Test with only Importance metric."""
    
    print("\n" + "="*70)
    print("TEST: Importance Only")
    print("="*70)
    
    importance_df = pd.DataFrame({
        "Feature": [f"desc_{i}" for i in range(5)],
        "Importance": [0.5, 0.3, 0.15, 0.04, 0.01],
    })
    
    print("\nTesting with only Importance metric...")
    result = suggest_descriptor_pruning(
        shap_df=None,
        importance_df=importance_df,
        method="absolute",
        threshold=0.1,
        verbose=False,
    )
    
    print("✓ Function executed with Importance only")
    print(f"  - Output shape: {result.shape}")
    print(f"  - SHAP_Score all NaN: {result['SHAP_Score'].isna().all()}")
    print(f"  - Importance_Score has values: {result['Importance_Score'].notna().all()}")


def test_error_handling():
    """Test error handling."""
    
    print("\n" + "="*70)
    print("TEST: Error Handling")
    print("="*70)
    
    print("\n1. Testing with neither metric...")
    try:
        suggest_descriptor_pruning(
            shap_df=None,
            importance_df=None,
            verbose=False,
        )
        print("✗ Should have raised ValueError")
    except ValueError as e:
        print(f"✓ Correctly raised ValueError: {str(e)[:50]}...")
    
    print("\n2. Testing with absolute method but no threshold...")
    shap_df = pd.DataFrame({
        "feature": ["desc_0"],
        "MeanAbsSHAP": [0.5],
    })
    try:
        suggest_descriptor_pruning(
            shap_df=shap_df,
            method="absolute",
            threshold=None,
            verbose=False,
        )
        print("✗ Should have raised ValueError")
    except ValueError as e:
        print(f"✓ Correctly raised ValueError: {str(e)[:50]}...")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("DESCRIPTOR PRUNING FUNCTION TESTS")
    print("="*70)
    
    try:
        test_basic_functionality()
        test_shap_only()
        test_importance_only()
        test_error_handling()
        
        print("\n" + "="*70)
        print("ALL TESTS PASSED ✓")
        print("="*70)
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
