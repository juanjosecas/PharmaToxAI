"""
Example: Using suggest_descriptor_pruning with reg_shap and importance_df objects.

This script shows how to apply descriptor pruning when you have:
- reg_shap: Dictionary returned from explain_with_shap() or explain_class_shap()
- importance_df: DataFrame with Feature, Importance, Pct, Cumulative_Pct columns
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from pharmatoxai.evaluation import suggest_descriptor_pruningfrom pharmatoxai.evaluation import suggest_descriptor_pruning


# ============================================================================
# EXAMPLE 1: Basic usage with your data structure
# ============================================================================

def example_1_basic_usage(reg_shap, importance_df):
    """
    Most straightforward use: combine both metrics with equal weight.
    
    Args:
        reg_shap: Dictionary from explain_with_shap() or explain_class_shap()
        importance_df: DataFrame with Feature, Importance columns
    """
    print("\n" + "="*75)
    print("EXAMPLE 1: Basic Usage - Equal Weight to Both Metrics")
    print("="*75)
    
    # Extract SHAP DataFrame from reg_shap dictionary
    shap_df = reg_shap['feature_importance']
    
    # Call pruning function
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method='percentile',
        percentile=25.0,  # Remove bottom 25%
        verbose=True,
    )
    
    print("\nPruning Results (first 10 rows):")
    print(pruning_result.head(10))
    
    # Get features to remove
    features_to_remove = pruning_result[
        pruning_result['Recommendation'] == 'PRUNE'
    ]['Feature'].tolist()
    
    print(f"\n✓ Features recommended for removal ({len(features_to_remove)}):")
    print(features_to_remove)
    
    return pruning_result, features_to_remove


# ============================================================================
# EXAMPLE 2: SHAP-focused pruning (trust SHAP more)
# ============================================================================

def example_2_shap_focused(reg_shap, importance_df):
    """
    Give more weight to SHAP analysis (70% SHAP, 30% importance).
    Use this if you trust SHAP values more for this model.
    """
    print("\n" + "="*75)
    print("EXAMPLE 2: SHAP-Focused (70% SHAP, 30% Importance)")
    print("="*75)
    
    shap_df = reg_shap['feature_importance']
    
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.7,           # Trust SHAP more
        importance_weight=0.3,
        method='percentile',
        percentile=20.0,           # More conservative: remove bottom 20%
        verbose=True,
    )
    
    print("\nPruning Results Summary:")
    print(f"Total features: {len(pruning_result)}")
    print(f"To PRUNE: {(pruning_result['Recommendation'] == 'PRUNE').sum()}")
    print(f"To KEEP: {(pruning_result['Recommendation'] == 'KEEP').sum()}")
    print(f"UNCERTAIN: {(pruning_result['Recommendation'] == 'UNCERTAIN').sum()}")
    
    return pruning_result


# ============================================================================
# EXAMPLE 3: Conservative pruning with absolute threshold
# ============================================================================

def example_3_conservative_absolute(reg_shap, importance_df):
    """
    Use absolute threshold: only remove features with combined score < 0.1.
    This is more conservative - only removes clearly low-importance features.
    """
    print("\n" + "="*75)
    print("EXAMPLE 3: Conservative Pruning (Absolute Threshold = 0.1)")
    print("="*75)
    
    shap_df = reg_shap['feature_importance']
    
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method='absolute',
        threshold=0.1,             # Only prune if combined_score < 0.1
        verbose=True,
    )
    
    print("\nConservative Pruning Results:")
    print(f"Features with combined_score < 0.1: {(pruning_result['Recommendation'] == 'PRUNE').sum()}")
    
    # Show the borderline features
    print("\nBorderline features (0.08 to 0.15):")
    borderline = pruning_result[
        (pruning_result['Combined_Score'] >= 0.08) & 
        (pruning_result['Combined_Score'] <= 0.15)
    ]
    print(borderline[['Feature', 'SHAP_Score', 'Importance_Score', 'Combined_Score', 'Recommendation']])
    
    return pruning_result


# ============================================================================
# EXAMPLE 4: Using SHAP only (when importance_df is unreliable)
# ============================================================================

def example_4_shap_only(reg_shap):
    """
    Sometimes you may want to use SHAP alone (e.g., if importance_df is unreliable).
    """
    print("\n" + "="*75)
    print("EXAMPLE 4: SHAP-Only Pruning (Ignore Importance)")
    print("="*75)
    
    shap_df = reg_shap['feature_importance']
    
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=None,        # Only use SHAP
        method='percentile',
        percentile=30.0,
        verbose=True,
    )
    
    print("\nSHAP-Only Results:")
    print(f"Total features: {len(pruning_result)}")
    print(pruning_result[['Feature', 'SHAP_Score', 'Combined_Score', 'Recommendation']].head(10))
    
    return pruning_result


# ============================================================================
# EXAMPLE 5: Workflow - Baseline → Prune → Validate
# ============================================================================

def example_5_full_workflow(reg_shap, importance_df, X_test, y_test, model):
    """
    Complete workflow:
    1. Get baseline metrics
    2. Identify features to prune
    3. (Future) Retrain model without pruned features
    4. (Future) Compare performance
    """
    print("\n" + "="*75)
    print("EXAMPLE 5: Full Pruning Workflow")
    print("="*75)
    
    shap_df = reg_shap['feature_importance']
    
    # Step 1: Get pruning recommendations
    print("\n[Step 1] Analyzing descriptor importance...")
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method='percentile',
        percentile=25.0,
        verbose=False,
    )
    
    # Step 2: Extract features to remove
    print("\n[Step 2] Identifying features to remove...")
    features_to_remove = pruning_result[
        pruning_result['Recommendation'] == 'PRUNE'
    ]['Feature'].tolist()
    
    features_to_keep = pruning_result[
        pruning_result['Recommendation'] != 'PRUNE'
    ]['Feature'].tolist()
    
    print(f"  • Original features: {len(pruning_result)}")
    print(f"  • Features to REMOVE: {len(features_to_remove)}")
    print(f"  • Features to KEEP: {len(features_to_keep)}")
    
    # Step 3: Show removal details
    print("\n[Step 3] Features recommended for removal:")
    removal_details = pruning_result[
        pruning_result['Recommendation'] == 'PRUNE'
    ][['Feature', 'SHAP_Score', 'Importance_Score', 'Combined_Score', 'Rationale']]
    
    for _, row in removal_details.iterrows():
        print(f"  • {row['Feature']}: "
              f"SHAP={row['SHAP_Score']:.4f}, "
              f"Importance={row['Importance_Score']:.4f}, "
              f"Combined={row['Combined_Score']:.4f}")
    
    print("\n[Step 4] Next steps:")
    print("  1. Filter X_train and X_test to keep only features_to_keep")
    print("  2. Retrain model with pruned feature set")
    print("  3. Compare performance (MAE, RMSE, R²)")
    print("  4. If performance acceptable, use pruned model in production")
    
    # Show example code for retraining
    print("\n[Code Example] How to prepare data for retraining:")
    print(f"""
    # Filter to keep only selected features
    X_train_pruned = X_train[features_to_keep]
    X_test_pruned = X_test[features_to_keep]
    
    # Retrain model
    from pharmatoxai.training import train_model
    pruned_model = train_model(X_train_pruned, y_train, model_type='xgboost')
    
    # Compare metrics
    baseline_score = model.score(X_test, y_test)
    pruned_score = pruned_model.score(X_test_pruned, y_test)
    
    print(f"Baseline R²: {{baseline_score:.4f}}")
    print(f"Pruned R²:   {{pruned_score:.4f}}")
    """)
    
    return pruning_result, features_to_keep, features_to_remove


# ============================================================================
# UTILITY: Helper to extract feature names from pruning results
# ============================================================================

def get_pruning_summary(pruning_result):
    """
    Helper function to quickly get summary from pruning results.
    """
    summary = {
        'total_features': len(pruning_result),
        'features_to_prune': pruning_result[pruning_result['Recommendation'] == 'PRUNE']['Feature'].tolist(),
        'features_to_keep': pruning_result[pruning_result['Recommendation'] == 'KEEP']['Feature'].tolist(),
        'uncertain_features': pruning_result[pruning_result['Recommendation'] == 'UNCERTAIN']['Feature'].tolist(),
        'n_prune': (pruning_result['Recommendation'] == 'PRUNE').sum(),
        'n_keep': (pruning_result['Recommendation'] == 'KEEP').sum(),
        'n_uncertain': (pruning_result['Recommendation'] == 'UNCERTAIN').sum(),
    }
    return summary


# ============================================================================
# MAIN: How to use with your actual data
# ============================================================================

if __name__ == '__main__':
    """
    Uncomment and modify to use with your actual reg_shap and importance_df objects.
    """
    
    print("\n" + "="*75)
    print("DESCRIPTOR PRUNING - USAGE EXAMPLES WITH reg_shap AND importance_df")
    print("="*75)
    
    # Pseudo-code showing how to load/use your data:
    print("""
    # Your actual workflow would be:
    
    # Step 1: Have your reg_shap from SHAP analysis
    # reg_shap = explain_with_shap(model, X_train, X_test)
    
    # Step 2: Have your importance_df from importance analysis
    # importance_df = importances_from_model(model, features, X_test, y_test)
    
    # Step 3: Apply pruning recommendations
    # ============================================================
    
    # Option A: Basic equal-weight combination
    pruning = suggest_descriptor_pruning(
        shap_df=reg_shap['feature_importance'],
        importance_df=importance_df,
        method='percentile',
        percentile=25.0,
    )
    
    # Option B: SHAP-focused (70/30 split)
    pruning = suggest_descriptor_pruning(
        shap_df=reg_shap['feature_importance'],
        importance_df=importance_df,
        shap_weight=0.7,
        importance_weight=0.3,
        method='percentile',
        percentile=20.0,
    )
    
    # Option C: Conservative - absolute threshold
    pruning = suggest_descriptor_pruning(
        shap_df=reg_shap['feature_importance'],
        importance_df=importance_df,
        method='absolute',
        threshold=0.1,
    )
    
    # Step 4: Get features to remove
    features_to_remove = pruning[pruning['Recommendation'] == 'PRUNE']['Feature'].tolist()
    
    # Step 5: Use with your model
    X_train_pruned = X_train[features_to_keep]
    X_test_pruned = X_test[features_to_keep]
    
    # Retrain and validate
    pruned_model = train_model(X_train_pruned, y_train)
    print(f"Baseline: {baseline_score:.4f}, Pruned: {pruned_score:.4f}")
    """)
    
    print("\n" + "="*75)
    print("Run the examples with: python scripts/example_pruning_with_your_data.py")
    print("="*75 + "\n")
