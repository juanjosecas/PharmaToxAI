"""
Example script demonstrating descriptor pruning using SHAP and feature importance.

This script shows how to use the suggest_descriptor_pruning() function to identify
which descriptors can be safely removed from a model without significant performance loss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pharmatoxai.evaluation import (
    explain_with_shap,
    importances_from_model,
    suggest_descriptor_pruning,
))


def create_example_data():
    """Create synthetic SHAP and importance DataFrames for demonstration."""
    
    # Simulate SHAP importance DataFrame (as returned by explain_with_shap)
    shap_df = pd.DataFrame({
        "feature": [
            "desc_0", "desc_1", "desc_2", "desc_3", "desc_4",
            "desc_5", "desc_6", "desc_7", "desc_8", "desc_9",
        ],
        "MeanAbsSHAP": [0.45, 0.38, 0.31, 0.22, 0.18, 0.12, 0.08, 0.05, 0.02, 0.01],
    })
    
    # Simulate feature importance DataFrame (as returned by importances_from_model)
    importance_df = pd.DataFrame({
        "Feature": [
            "desc_0", "desc_1", "desc_2", "desc_3", "desc_4",
            "desc_5", "desc_6", "desc_7", "desc_8", "desc_9",
        ],
        "Importance": [0.42, 0.35, 0.28, 0.20, 0.16, 0.10, 0.07, 0.04, 0.02, 0.01],
    })
    
    return shap_df, importance_df


def example_1_both_metrics():
    """Example 1: Using both SHAP and feature importance together."""
    
    print("\n" + "="*70)
    print("EXAMPLE 1: Pruning with both SHAP and Feature Importance")
    print("="*70)
    
    shap_df, importance_df = create_example_data()
    
    # Suggest pruning using both metrics with equal weight
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method="percentile",
        percentile=25.0,  # Bottom 25% will be suggested for pruning
        verbose=True,
    )
    
    print("\nDetailed Pruning Recommendations:")
    print(pruning_result.to_string(index=False))
    
    # Show only features recommended for pruning
    prune_mask = pruning_result["Recommendation"] == "PRUNE"
    if prune_mask.any():
        print("\n" + "="*70)
        print("Features to PRUNE:")
        print("="*70)
        print(pruning_result[prune_mask][["Feature", "Combined_Score", "Rationale"]].to_string(index=False))


def example_2_shap_only():
    """Example 2: Using only SHAP values for pruning."""
    
    print("\n" + "="*70)
    print("EXAMPLE 2: Pruning with SHAP only")
    print("="*70)
    
    shap_df, _ = create_example_data()
    
    # Suggest pruning using only SHAP metric
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=None,
        method="percentile",
        percentile=20.0,  # Bottom 20%
        verbose=True,
    )
    
    print("\nSummary Statistics:")
    print(pruning_result[["Feature", "SHAP_Score", "Combined_Score", "Recommendation"]].to_string(index=False))


def example_3_importance_only():
    """Example 3: Using only feature importance for pruning."""
    
    print("\n" + "="*70)
    print("EXAMPLE 3: Pruning with Feature Importance only")
    print("="*70)
    
    _, importance_df = create_example_data()
    
    # Suggest pruning using only importance metric
    pruning_result = suggest_descriptor_pruning(
        shap_df=None,
        importance_df=importance_df,
        method="absolute",
        threshold=0.08,  # Features with importance < 0.08 are pruned
        verbose=True,
    )
    
    print("\nPruning Results:")
    print(pruning_result[["Feature", "Importance_Score", "Combined_Score", "Recommendation"]].to_string(index=False))


def example_4_different_weights():
    """Example 4: Using different weights to emphasize SHAP over importance."""
    
    print("\n" + "="*70)
    print("EXAMPLE 4: Pruning with SHAP weight = 0.7, Importance weight = 0.3")
    print("="*70)
    
    shap_df, importance_df = create_example_data()
    
    # Emphasize SHAP by giving it higher weight
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.7,
        importance_weight=0.3,
        method="percentile",
        percentile=30.0,
        verbose=True,
    )
    
    # Compare with equal weights
    print("\nComparison with equal weights (Example 1):")
    shap_df, importance_df = create_example_data()
    equal_weights = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method="percentile",
        percentile=30.0,
        verbose=False,
    )
    
    comparison = pd.DataFrame({
        "Feature": pruning_result["Feature"],
        "Combined_Score_70_30": pruning_result["Combined_Score"],
        "Recommendation_70_30": pruning_result["Recommendation"],
        "Combined_Score_50_50": equal_weights["Combined_Score"],
        "Recommendation_50_50": equal_weights["Recommendation"],
    })
    
    print("\nDetailed Comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    print("\n" + "="*70)
    print("DESCRIPTOR PRUNING EXAMPLES")
    print("="*70)
    
    # Run all examples
    example_1_both_metrics()
    example_2_shap_only()
    example_3_importance_only()
    example_4_different_weights()
    
    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70)
    print("\nKey takeaways:")
    print("  1. Use suggest_descriptor_pruning() after computing SHAP and/or importance")
    print("  2. Combine both metrics for more robust recommendations")
    print("  3. Adjust weights based on which metric you trust more")
    print("  4. Use 'percentile' method for top-N-percent pruning")
    print("  5. Use 'absolute' method for fixed threshold pruning")
