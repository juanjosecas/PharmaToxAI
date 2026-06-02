#!/usr/bin/env python
"""
TEST: Show exactly how discretization thresholds map to labels.

This script demonstrates the NEW explain_discretization() function
that shows you EXACTLY what labels you'll get for each value range.

Run this to see the mapping before applying discretization to your data!
"""

import sys
import numpy as np
import pandas as pd

# Add PharmaToxAI to path if needed
try:
    from pharmatoxai.discretization import discretize_endpoint, explain_discretization
except ImportError:
    print("ERROR: Could not import pharmatoxai.discretization")
    print("Make sure PharmaToxAI is in your Python path")
    sys.exit(1)


def test_binary_with_threshold_100():
    """Test binary classification with threshold 100."""
    print("\n" + "="*80)
    print("TEST 1: BINARY CLASSIFICATION - Threshold 100")
    print("="*80)
    
    print("\n📋 MAPPING TABLE (Use this to understand the classification):")
    explanation = explain_discretization(
        strategy='binary',
        thresholds=[100],
        labels=['Low', 'High']
    )
    print(explanation.to_string())
    
    print("\n✅ MEANING:")
    print("   • Any value < 100      →  gets label 'Low' (Class 0)")
    print("   • Any value >= 100     →  gets label 'High' (Class 1)")
    
    # Test with real data
    test_values = pd.Series([0, 50, 99, 100, 125, 150, np.nan, 200])
    print("\n📊 APPLYING TO TEST DATA:")
    print(f"Input values: {test_values.values}")
    
    result = discretize_endpoint(
        test_values,
        strategy='binary',
        thresholds=[100],
        labels=['Low', 'High']
    )
    print(f"Output labels: {result.values}")
    
    print("\n🔍 DETAILED MAPPING:")
    mapping_df = pd.DataFrame({
        'Input_Value': test_values,
        'Output_Label': result,
        'Rule': test_values.apply(lambda x: 'NaN (preserved)' if pd.isna(x) else ('< 100' if x < 100 else '>= 100'))
    })
    print(mapping_df.to_string(index=False))
    
    print("\n✅ SUCCESS: Now you KNOW what labels you're getting!")


def test_multiclass_thresholds():
    """Test multiclass with thresholds [50, 100]."""
    print("\n" + "="*80)
    print("TEST 2: MULTICLASS CLASSIFICATION - Thresholds [50, 100]")
    print("="*80)
    
    print("\n📋 MAPPING TABLE:")
    explanation = explain_discretization(
        strategy='multiclass',
        thresholds=[50, 100],
        labels=['Low', 'Medium', 'High']
    )
    print(explanation.to_string())
    
    print("\n✅ MEANING:")
    print("   • value <= 50          →  'Low' (Class 0)")
    print("   • 50 < value <= 100    →  'Medium' (Class 1)")
    print("   • value > 100          →  'High' (Class 2)")
    
    # Test with real data
    test_values = pd.Series([0, 25, 50, 51, 75, 100, 101, 150, np.nan])
    print("\n📊 APPLYING TO TEST DATA:")
    print(f"Input values: {test_values.values}")
    
    result = discretize_endpoint(
        test_values,
        strategy='multiclass',
        thresholds=[50, 100],
        labels=['Low', 'Medium', 'High']
    )
    print(f"Output labels: {result.values}")
    
    print("\n🔍 DETAILED MAPPING:")
    def get_rule(x):
        if pd.isna(x):
            return 'NaN (preserved)'
        elif x <= 50:
            return '<= 50'
        elif x <= 100:
            return '50 < val <= 100'
        else:
            return '> 100'
    
    mapping_df = pd.DataFrame({
        'Input_Value': test_values,
        'Output_Label': result,
        'Rule': test_values.apply(get_rule)
    })
    print(mapping_df.to_string(index=False))
    
    print("\n✅ SUCCESS: Now you KNOW what labels you're getting!")


def test_quantile_with_data():
    """Test quantile-based discretization with actual data."""
    print("\n" + "="*80)
    print("TEST 3: QUANTILE-BASED DISCRETIZATION (3 equal-frequency bins)")
    print("="*80)
    
    # Generate sample data
    np.random.seed(42)
    test_data = pd.Series(np.random.gamma(shape=2, scale=20, size=100))
    
    print("\n📋 MAPPING TABLE (based on your actual data):")
    explanation = explain_discretization(
        strategy='quantile',
        thresholds=[3],
        labels=['Low', 'Medium', 'High'],
        data_sample=test_data
    )
    print(explanation.to_string())
    
    print("\n✅ MEANING:")
    print("   • Each bin contains approximately 1/3 of your data")
    print("   • Boundaries are determined by your actual distribution")
    print("   • NaN values are preserved")
    
    # Apply discretization
    result = discretize_endpoint(
        test_data,
        strategy='quantile',
        thresholds=[3],
        labels=['Low', 'Medium', 'High']
    )
    
    print("\n📊 CLASS DISTRIBUTION AFTER BINNING:")
    print(result.value_counts().sort_index())
    
    print("\n✅ SUCCESS: Quantile binning applied based on data distribution!")


def real_world_example_pampa():
    """Real-world example: PAMPA permeability classification."""
    print("\n" + "="*80)
    print("REAL-WORLD EXAMPLE: PAMPA Permeability Classification")
    print("="*80)
    
    print("\n📋 Typical PAMPA threshold: 1e-6 cm/sec")
    print("(Low permeability = poor drug candidate)\n")
    
    explanation = explain_discretization(
        strategy='binary',
        thresholds=[1e-6],
        labels=['Low_Permeability', 'High_Permeability']
    )
    print(explanation.to_string())
    
    print("\n✅ MEANING:")
    print("   • Permeability < 1e-6  →  'Low_Permeability' (poorly absorbed)")
    print("   • Permeability >= 1e-6 →  'High_Permeability' (well absorbed)")
    
    # Simulate PAMPA data
    pampa_data = pd.Series([
        0.5e-6,    # Below threshold
        0.9e-6,    # Below threshold
        1.0e-6,    # At threshold (will be High)
        1.5e-6,    # Above threshold
        2.0e-6,    # Well above
        5.0e-6,    # Very high
        np.nan,    # Missing
    ])
    
    result = discretize_endpoint(
        pampa_data,
        strategy='binary',
        thresholds=[1e-6],
        labels=['Low_Permeability', 'High_Permeability']
    )
    
    print("\n📊 SAMPLE PAMPA VALUES:")
    mapping_df = pd.DataFrame({
        'Permeability (cm/sec)': pampa_data.apply(lambda x: f'{x:.1e}' if pd.notna(x) else 'NaN'),
        'Classification': result,
        'Passes_Rule': pampa_data.apply(lambda x: 'N/A' if pd.isna(x) else ('>= 1e-6 ✓' if x >= 1e-6 else '< 1e-6 ✗'))
    })
    print(mapping_df.to_string(index=False))
    
    print("\n✅ SUCCESS: Now you know EXACTLY which compounds pass the threshold!")


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("DISCRETIZATION THRESHOLD MAPPING - TEST SUITE")
    print("="*80)
    print("\nThis script shows you EXACTLY how your thresholds map to class labels")
    print("BEFORE you apply them to your real dataset!")
    
    test_binary_with_threshold_100()
    test_multiclass_thresholds()
    test_quantile_with_data()
    real_world_example_pampa()
    
    print("\n" + "="*80)
    print("✅ ALL TESTS COMPLETED")
    print("="*80)
    print("\n🎯 KEY TAKEAWAYS:")
    print("   1. Use explain_discretization() to see the EXACT mapping BEFORE applying")
    print("   2. Check the 'Condition' column to understand what rule each class uses")
    print("   3. Verify example values fall in the expected range")
    print("   4. Now you can confidently use discretize_endpoint() on your data!")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
