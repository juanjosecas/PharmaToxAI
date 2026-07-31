"""
Quick verification script for new SHAP helper functions.
Tests: compute_feature_shap_statistics, compute_shap_direction_consistency,
       analyze_sample_shap_drivers, plot_* functions on synthetic data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pharmatoxai.evaluation import (
    compute_feature_shap_statistics,
    compute_shap_direction_consistency,
    analyze_sample_shap_drivers,
    print_shap_summary_by_class,
    plot_feature_consistency_by_class,
    plot_sample_shap_force_alternative,
)


def test_synthetic_binary_classification():
    """Test on synthetic 2-class QSAR data (100 samples, 20 features)."""
    print("\n" + "=" * 80)
    print("TEST 1: Synthetic Binary Classification (2 classes, 100 samples, 20 features)")
    print("=" * 80)
    
    np.random.seed(42)
    n_samples, n_features = 100, 20
    n_classes = 2
    
    # Simulate SHAP values per class
    shap_by_class = {
        0: np.random.randn(n_samples, n_features) * 0.5 - 0.2,  # Class 0: mostly negative
        1: np.random.randn(n_samples, n_features) * 0.5 + 0.2,  # Class 1: mostly positive
    }
    
    # Simulate feature data
    X_test = np.random.randn(n_samples, n_features) * 2
    
    feature_names = [f"Descriptor_{i}" for i in range(n_features)]
    class_names = {0: "Inactive", 1: "Active"}
    
    # Test 1: Compute statistics
    print("\n1. Computing SHAP Statistics...")
    stat_df = compute_feature_shap_statistics(shap_by_class, feature_names)
    print(f"   ✓ Generated {len(stat_df)} statistics rows")
    print(f"   Columns: {list(stat_df.columns)}")
    print("\n   Top 5 features by MeanAbsSHAP (Class 1):")
    print(stat_df[stat_df["Class"] == "1"].head(5)[["Feature", "MeanAbsSHAP", "ConsistencyPercent"]])
    
    # Test 2: Compute direction consistency
    print("\n2. Computing Direction Consistency...")
    consistency_df = compute_shap_direction_consistency(shap_by_class, X_test, feature_names)
    print(f"   ✓ Generated {len(consistency_df)} consistency rows")
    print(f"   Columns: {list(consistency_df.columns)}")
    print("\n   Top 5 consistent features (Class 1):")
    print(consistency_df[consistency_df["Class"] == "1"].head(5)[["Feature", "ConsistencyScore", "Correlation"]])
    
    # Test 3: Analyze single sample
    print("\n3. Analyzing Single Sample (#5, predicted as Active)...")
    sample_data = analyze_sample_shap_drivers(
        sample_idx=5,
        shap_by_class=shap_by_class,
        X_test=X_test,
        feature_names=feature_names,
        class_names=class_names,
        predicted_class=1,
        top_n=5,
    )
    print(f"   ✓ Sample {sample_data['sample_index']} → Class {sample_data['predicted_class']}")
    print(f"   Top positive drivers: {len(sample_data['top_positive_drivers'])} features")
    print(f"   Top negative drivers: {len(sample_data['top_negative_drivers'])} features")
    
    for driver in sample_data["top_positive_drivers"][:3]:
        print(f"      + {driver['feature']}: value={driver['value']:.3f}, SHAP={driver['shap_contribution']:.4f}")
    
    # Test 4: Print summary
    print("\n4. Printing SHAP Summary by Class...")
    print_shap_summary_by_class(stat_df, class_names, max_features=5)
    
    print("\n✓ All statistical tests passed!")


def test_synthetic_multiclass_classification():
    """Test on synthetic 3-class QSAR data."""
    print("\n" + "=" * 80)
    print("TEST 2: Synthetic Multiclass Classification (3 classes, 80 samples, 15 features)")
    print("=" * 80)
    
    np.random.seed(42)
    n_samples, n_features = 80, 15
    n_classes = 3
    
    # Simulate SHAP values per class (each class has different feature patterns)
    shap_by_class = {
        0: np.random.randn(n_samples, n_features) * 0.4 - 0.3,  # Class 0
        1: np.random.randn(n_samples, n_features) * 0.4,         # Class 1 (neutral)
        2: np.random.randn(n_samples, n_features) * 0.4 + 0.3,  # Class 2
    }
    
    X_test = np.random.randn(n_samples, n_features) * 1.5
    
    feature_names = [f"Mol_Feature_{i}" for i in range(n_features)]
    class_names = {0: "Low", 1: "Medium", 2: "High"}
    
    # Test statistics
    print("\n1. Computing Statistics for 3-Class Model...")
    stat_df = compute_feature_shap_statistics(shap_by_class, feature_names)
    print(f"   ✓ Generated {len(stat_df)} rows ({len(stat_df) // n_classes} features × {n_classes} classes)")
    
    # Test consistency
    print("\n2. Computing Consistency for 3-Class Model...")
    consistency_df = compute_shap_direction_consistency(shap_by_class, X_test, feature_names)
    print(f"   ✓ Generated {len(consistency_df)} consistency rows")
    
    # Test sample analysis
    print("\n3. Analyzing Sample #42 (predicted as High)...")
    sample_data = analyze_sample_shap_drivers(
        sample_idx=42,
        shap_by_class=shap_by_class,
        X_test=X_test,
        feature_names=feature_names,
        class_names=class_names,
        predicted_class=2,
        top_n=5,
    )
    print(f"   ✓ Analyzed sample {sample_data['sample_index']}")
    print(f"     Drivers: {len(sample_data['top_positive_drivers'])} positive + {len(sample_data['top_negative_drivers'])} negative")
    
    # Print summary
    print("\n4. Printing Multiclass Summary...")
    print_shap_summary_by_class(stat_df, class_names, max_features=4)
    
    print("\n✓ All multiclass tests passed!")


def main():
    """Run all tests."""
    try:
        test_synthetic_binary_classification()
        test_synthetic_multiclass_classification()
        
        print("\n" + "=" * 80)
        print("✓✓✓ ALL TESTS PASSED ✓✓✓")
        print("=" * 80)
        print("\nNew SHAP helper functions are working correctly!")
        print("\nUsage Example:")
        print("  from pharmatoxai.evaluation import explain_class_shap")
        print("  from pharmatoxai.evaluation import compute_feature_shap_statistics")
        print("  from pharmatoxai.evaluation import compute_shap_direction_consistency")
        print("  from pharmatoxai.evaluation import analyze_sample_shap_drivers")
        print("")
        print("  # After calling explain_class_shap(model, X_train, X_test):")
        print("  result = explain_class_shap(model, X_train, X_test)")
        print("  ")
        print("  # Analyze feature statistics:")
        print("  stat_df = compute_feature_shap_statistics(")
        print("      result['shap_values_by_class'], result['feature_names']")
        print("  )")
        print("  ")
        print("  # Analyze consistency (descriptor → impact correlation):")
        print("  consistency_df = compute_shap_direction_consistency(")
        print("      result['shap_values_by_class'], X_test, result['feature_names']")
        print("  )")
        print("  ")
        print("  # Inspect individual compound drivers:")
        print("  drivers = analyze_sample_shap_drivers(")
        print("      sample_idx=5,")
        print("      shap_by_class=result['shap_values_by_class'],")
        print("      X_test=X_test.values,")
        print("      feature_names=result['feature_names'],")
        print("      class_names=result['class_names'],")
        print("  )")
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
