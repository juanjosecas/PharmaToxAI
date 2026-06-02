"""
Examples showing how thresholds map to class labels in discretization.

This script demonstrates the explain_discretization() function which shows
exactly how values are assigned to classes, so you know for sure what labels
you're getting.
"""

import numpy as np
import pandas as pd
from pharmatoxai.discretization import discretize_endpoint, explain_discretizationretization import discretize_endpoint, explain_discretization


def example_binary_classification():
    """Binary classification: understand exactly how threshold 100 works."""
    print("\n" + "="*80)
    print("EXAMPLE 1: BINARY CLASSIFICATION WITH THRESHOLD 100")
    print("="*80)
    
    # Show the mapping rules
    print("\n📋 HOW THE THRESHOLDS WORK:")
    explanation = explain_discretization(
        strategy='binary',
        thresholds=[100],
        labels=['Low', 'High']
    )
    print(explanation.to_string())
    print("\n✅ INTERPRETATION:")
    print("   • Any value < 100 → gets label 'Low' (Class 0)")
    print("   • Any value >= 100 → gets label 'High' (Class 1)")
    
    # Apply to sample data
    print("\n📊 APPLYING TO SAMPLE DATA:")
    sample_data = pd.Series([50, 75, 99, 100, 125, 150, np.nan])
    print("\nOriginal values:", sample_data.values)
    
    result = discretize_endpoint(
        sample_data,
        strategy='binary',
        thresholds=[100],
        labels=['Low', 'High']
    )
    print("Discretized labels:", result.values)
    
    # Show mapping
    print("\n🔍 VALUE → LABEL MAPPING:")
    for i, (val, label) in enumerate(zip(sample_data, result)):
        if pd.isna(val):
            print(f"   {i}: {val} → {label} (NaN preserved)")
        else:
            print(f"   {i}: {val:6.0f} → {label:6s}")


def example_multiclass_classification():
    """Multiclass classification: understand thresholds [50, 100]."""
    print("\n" + "="*80)
    print("EXAMPLE 2: MULTICLASS CLASSIFICATION WITH THRESHOLDS [50, 100]")
    print("="*80)
    
    # Show the mapping rules
    print("\n📋 HOW THE THRESHOLDS WORK:")
    explanation = explain_discretization(
        strategy='multiclass',
        thresholds=[50, 100],
        labels=['Low', 'Medium', 'High']
    )
    print(explanation.to_string())
    print("\n✅ INTERPRETATION:")
    print("   • value <= 50     → 'Low' (Class 0)")
    print("   • 50 < value <= 100  → 'Medium' (Class 1)")
    print("   • value > 100     → 'High' (Class 2)")
    
    # Apply to sample data
    print("\n📊 APPLYING TO SAMPLE DATA:")
    sample_data = pd.Series([25, 50, 51, 75, 100, 101, 150, np.nan])
    print("\nOriginal values:", sample_data.values)
    
    result = discretize_endpoint(
        sample_data,
        strategy='multiclass',
        thresholds=[50, 100],
        labels=['Low', 'Medium', 'High']
    )
    print("Discretized labels:", result.values)
    
    # Show mapping
    print("\n🔍 VALUE → LABEL MAPPING:")
    for i, (val, label) in enumerate(zip(sample_data, result)):
        if pd.isna(val):
            print(f"   {i}: {val} → {label} (NaN preserved)")
        else:
            rule = ""
            if val <= 50:
                rule = "≤ 50"
            elif val <= 100:
                rule = "50 < val ≤ 100"
            else:
                rule = "> 100"
            print(f"   {i}: {val:6.0f} → {label:8s} (rule: {rule})")


def example_permeability_classification():
    """Real-world example: PAMPA permeability classification (Low/High)."""
    print("\n" + "="*80)
    print("EXAMPLE 3: PAMPA PERMEABILITY CLASSIFICATION")
    print("="*80)
    
    print("\n📋 PAMPA threshold = 1e-6 cm/sec (typical cutoff)")
    explanation = explain_discretization(
        strategy='binary',
        thresholds=[1e-6],
        labels=['Low', 'High']
    )
    print(explanation.to_string())
    
    # Simulate PAMPA data
    print("\n📊 SAMPLE PAMPA PERMEABILITY VALUES:")
    pampa_values = pd.Series([
        0.5e-6,    # Below threshold
        0.9e-6,    # Below threshold
        1.0e-6,    # At threshold (will be High)
        1.5e-6,    # Above threshold
        2.0e-6,    # Above threshold
        5.0e-6,    # High permeability
        np.nan,    # Missing value
    ])
    
    result = discretize_endpoint(
        pampa_values,
        strategy='binary',
        thresholds=[1e-6],
        labels=['Low', 'High']
    )
    
    print("\n🔍 PERMEABILITY → CLASS MAPPING:")
    for i, (val, label) in enumerate(zip(pampa_values, result)):
        if pd.isna(val):
            print(f"   {i}: {val} → {label} (missing data)")
        else:
            rule = "< 1e-6 (Low)" if val < 1e-6 else ">= 1e-6 (High)"
            print(f"   {i}: {val:.1e} → {label:6s} ({rule})")


def example_quantile_based():
    """Quantile-based discretization with actual data."""
    print("\n" + "="*80)
    print("EXAMPLE 4: QUANTILE-BASED DISCRETIZATION (3 equal-frequency bins)")
    print("="*80)
    
    # Create sample data
    data = pd.Series(np.random.gamma(shape=2, scale=20, size=1000))
    
    # Show the mapping rules based on actual data
    print("\n📋 HOW QUANTILE BINNING WORKS (with your actual data):")
    explanation = explain_discretization(
        strategy='quantile',
        thresholds=[3],
        labels=['Low', 'Medium', 'High'],
        data_sample=data
    )
    print(explanation.to_string())
    print("\n✅ INTERPRETATION:")
    print("   • Each bin contains approximately 1/3 of your data")
    print("   • Boundaries are determined by your actual data distribution")
    
    # Apply discretization
    print("\n📊 APPLYING TO SAMPLE DATA:")
    result = discretize_endpoint(
        data,
        strategy='quantile',
        thresholds=[3],
        labels=['Low', 'Medium', 'High']
    )
    
    # Show distribution
    print("\nClass distribution after binning:")
    print(result.value_counts().sort_index())


def check_my_discretization(values, threshold, labels):
    """
    Quick check: Show exactly how YOUR values will be classified.
    
    Usage:
        my_values = [50, 75, 100, 125, 150]
        check_my_discretization(my_values, threshold=100, labels=['Low', 'High'])
    """
    print("\n" + "="*80)
    print(f"QUICK CHECK: threshold={threshold}, labels={labels}")
    print("="*80)
    
    # Show the rule
    explanation = explain_discretization(
        strategy='binary',
        thresholds=[threshold],
        labels=labels
    )
    print("\n📋 Classification Rule:")
    print(explanation[['Class_Label', 'Condition']].to_string(index=False))
    
    # Apply to provided values
    print("\n📊 Your Values:")
    series = pd.Series(values) if not isinstance(values, pd.Series) else values
    result = discretize_endpoint(
        series,
        strategy='binary',
        thresholds=[threshold],
        labels=labels
    )
    
    print("\n🔍 VALUE → LABEL MAPPING:")
    for val, label in zip(series, result):
        if pd.isna(val):
            print(f"   {val} → {label}")
        else:
            print(f"   {val:8.2f} → {label:8s}")


if __name__ == "__main__":
    # Run all examples
    example_binary_classification()
    example_multiclass_classification()
    example_permeability_classification()
    example_quantile_based()
    
    # You can also use this for quick checks:
    print("\n" + "="*80)
    print("QUICK CHECK EXAMPLE")
    print("="*80)
    check_my_discretization(
        values=[20, 50, 75, 100, 125, 150],
        threshold=100,
        labels=['Low', 'High']
    )
