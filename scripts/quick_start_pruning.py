"""
QUICK START: Using suggest_descriptor_pruning with reg_shap and importance_df

This script shows the 3 ways to use the pruning function with your actual data structure.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pharmatoxai.evaluation import (
    suggest_descriptor_pruning,
    suggest_descriptor_pruning_from_shap_dict,
)


# ============================================================================
# YOUR DATA STRUCTURE (as provided)
# ============================================================================

# You have:
# 1. reg_shap = {'explainer': ..., 'shap_values': ..., 'feature_importance': df, 
#                'X_test_used': df, 'actual_model': pipeline, 'is_pipeline': bool}
# 2. importance_df = DataFrame with columns: Feature, Importance, Pct, Cumulative_Pct


# ============================================================================
# METHOD 1: Direct usage (simplest)
# ============================================================================

def method_1_direct_usage(reg_shap, importance_df):
    """
    SIMPLEST WAY: Pass the DataFrame directly extracted from reg_shap.
    
    This is what you'll use most of the time.
    """
    print("\n" + "="*75)
    print("METHOD 1: Direct Usage (MOST COMMON)")
    print("="*75)
    
    # Extract SHAP DataFrame from the dictionary
    shap_df = reg_shap['feature_importance']
    
    print(f"\nShap DataFrame shape: {shap_df.shape}")
    print(f"Importance DataFrame shape: {importance_df.shape}")
    print(f"\nShap columns: {shap_df.columns.tolist()}")
    print(f"Importance columns: {importance_df.columns.tolist()}")
    
    # Call the function
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,           # Extract from reg_shap
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method='percentile',
        percentile=25.0,
    )
    
    print(f"\n✓ Pruning complete!")
    print(f"Features to PRUNE: {(pruning_result['Recommendation'] == 'PRUNE').sum()}")
    print(f"Features to KEEP: {(pruning_result['Recommendation'] == 'KEEP').sum()}")
    
    return pruning_result


# ============================================================================
# METHOD 2: Using convenience wrapper (cleaner)
# ============================================================================

def method_2_convenience_wrapper(reg_shap, importance_df):
    """
    CLEANER WAY: Use the wrapper that accepts reg_shap dictionary directly.
    
    Less code, automatically extracts feature_importance from the dict.
    """
    print("\n" + "="*75)
    print("METHOD 2: Using Convenience Wrapper (CLEANER)")
    print("="*75)
    
    # Pass the entire reg_shap dictionary
    pruning_result = suggest_descriptor_pruning_from_shap_dict(
        shap_dict=reg_shap,          # Pass entire dictionary
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method='percentile',
        percentile=25.0,
    )
    
    print(f"\n✓ Pruning complete!")
    
    return pruning_result


# ============================================================================
# METHOD 3: SHAP-only (when importance is unreliable)
# ============================================================================

def method_3_shap_only(reg_shap):
    """
    USE THIS when: You only trust SHAP or importance_df is not available.
    """
    print("\n" + "="*75)
    print("METHOD 3: SHAP-Only Pruning")
    print("="*75)
    
    shap_df = reg_shap['feature_importance']
    
    pruning_result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=None,         # Don't use importance
        method='percentile',
        percentile=30.0,
    )
    
    print(f"\n✓ SHAP-only pruning complete!")
    
    return pruning_result


# ============================================================================
# PRACTICAL WORKFLOW: How to use the results
# ============================================================================

def workflow_extract_and_retrain(reg_shap, importance_df, X_train, X_test, y_train, y_test):
    """
    Complete workflow:
    1. Get pruning recommendations
    2. Extract features to remove
    3. Prepare new feature sets
    4. (Optional) Retrain model
    5. Compare performance
    """
    print("\n" + "="*75)
    print("COMPLETE WORKFLOW: Prune → Retrain → Validate")
    print("="*75)
    
    # Step 1: Get recommendations
    print("\n[1/4] Getting pruning recommendations...")
    pruning = suggest_descriptor_pruning_from_shap_dict(
        shap_dict=reg_shap,
        importance_df=importance_df,
        method='percentile',
        percentile=25.0,
        verbose=False,  # Suppress verbose output for cleaner workflow
    )
    
    # Step 2: Extract feature lists
    print("[2/4] Extracting feature lists...")
    features_to_remove = pruning[
        pruning['Recommendation'] == 'PRUNE'
    ]['Feature'].tolist()
    
    features_to_keep = pruning[
        pruning['Recommendation'] != 'PRUNE'
    ]['Feature'].tolist()
    
    print(f"  • Original features: {len(pruning)}")
    print(f"  • Features to REMOVE: {len(features_to_remove)}")
    print(f"  • Features to KEEP: {len(features_to_keep)}")
    
    # Step 3: Prepare data
    print("[3/4] Preparing pruned feature sets...")
    X_train_pruned = X_train[features_to_keep]
    X_test_pruned = X_test[features_to_keep]
    print(f"  ✓ X_train shape: {X_train.shape} → {X_train_pruned.shape}")
    print(f"  ✓ X_test shape: {X_test.shape} → {X_test_pruned.shape}")
    
    # Step 4: (Optional) Show what was removed
    print("[4/4] Features removed:")
    for i, feature in enumerate(features_to_remove[:5], 1):
        print(f"  {i}. {feature}")
    if len(features_to_remove) > 5:
        print(f"  ... and {len(features_to_remove) - 5} more")
    
    print("\n✓ Workflow complete!")
    print("\nNext: Use X_train_pruned and X_test_pruned to retrain model")
    
    return X_train_pruned, X_test_pruned, features_to_keep, features_to_remove


# ============================================================================
# QUICK REFERENCE: All parameter options
# ============================================================================

def quick_reference():
    """Print quick reference for all pruning options."""
    print("\n" + "="*75)
    print("QUICK REFERENCE: All Pruning Options")
    print("="*75)
    
    print("""
WEIGHTING (control metric importance):
  - shap_weight=0.5, importance_weight=0.5     (equal weight)
  - shap_weight=0.7, importance_weight=0.3     (trust SHAP more)
  - shap_weight=0.3, importance_weight=0.7     (trust importance more)

THRESHOLD METHOD:
  - method='percentile', percentile=25.0        (remove bottom 25% - DEFAULT)
  - method='percentile', percentile=20.0        (remove bottom 20% - conservative)
  - method='percentile', percentile=30.0        (remove bottom 30% - aggressive)
  - method='absolute', threshold=0.1            (remove if score < 0.1)
  - method='absolute', threshold=0.15           (remove if score < 0.15)

COMBINING (when you have both metrics):
  pruning = suggest_descriptor_pruning_from_shap_dict(
      shap_dict=reg_shap,
      importance_df=importance_df,
      shap_weight=0.6,
      importance_weight=0.4,
      method='percentile',
      percentile=25.0,
  )

SHAP-ONLY (when importance is unreliable):
  pruning = suggest_descriptor_pruning_from_shap_dict(
      shap_dict=reg_shap,
      importance_df=None,    # Don't use importance
      method='percentile',
      percentile=30.0,
  )

CONSERVATIVE (only remove clearly unimportant features):
  pruning = suggest_descriptor_pruning_from_shap_dict(
      shap_dict=reg_shap,
      importance_df=importance_df,
      method='absolute',
      threshold=0.1,  # Remove only if combined_score < 0.1
  )

GETTING RESULTS:
  features_to_prune = pruning[pruning['Recommendation'] == 'PRUNE']['Feature'].tolist()
  features_to_keep = pruning[pruning['Recommendation'] == 'KEEP']['Feature'].tolist()
    """)


# ============================================================================
# EXAMPLE: Copy-paste ready code for your notebook
# ============================================================================

def notebook_copy_paste_example():
    """Code you can directly copy-paste into your notebook."""
    print("\n" + "="*75)
    print("COPY-PASTE INTO YOUR NOTEBOOK")
    print("="*75)
    
    code = """
# ============================================================
# DESCRIPTOR PRUNING: Copy this to your notebook
# ============================================================

from pharmatoxai.evaluation import suggest_descriptor_pruning_from_shap_dict

# Assuming you have:
# - reg_shap: from explain_with_shap() or explain_class_shap()
# - importance_df: from importances_from_model()

# Get pruning recommendations
pruning = suggest_descriptor_pruning_from_shap_dict(
    shap_dict=reg_shap,
    importance_df=importance_df,
    shap_weight=0.5,
    importance_weight=0.5,
    method='percentile',
    percentile=25.0,
)

# Option 1: View all recommendations
print(pruning)

# Option 2: Get features to remove
features_to_remove = pruning[pruning['Recommendation'] == 'PRUNE']['Feature'].tolist()
features_to_keep = pruning[pruning['Recommendation'] != 'PRUNE']['Feature'].tolist()

print(f"Remove: {len(features_to_remove)} features")
print(f"Keep:   {len(features_to_keep)} features")

# Option 3: Prepare data for retraining
X_train_pruned = X_train[features_to_keep]
X_test_pruned = X_test[features_to_keep]

# Option 4: Retrain model (if needed)
# from pharmatoxai.training import train_model
# pruned_model = train_model(X_train_pruned, y_train)
    """
    
    print(code)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*75)
    print("DESCRIPTOR PRUNING - QUICK START GUIDE")
    print("="*75)
    
    print("""
This script shows HOW to use suggest_descriptor_pruning() with your data.

YOUR DATA STRUCTURE:
  • reg_shap: dict with 'feature_importance' DataFrame
  • importance_df: DataFrame with columns Feature, Importance, Pct, Cumulative_Pct

THREE WAYS TO USE:
  1. Direct:        suggest_descriptor_pruning(shap_df=..., importance_df=...)
  2. Wrapper:       suggest_descriptor_pruning_from_shap_dict(shap_dict=..., ...)
  3. SHAP-only:     suggest_descriptor_pruning(shap_df=..., importance_df=None)

For complete examples with real data, see:
  • scripts/example_descriptor_pruning.py
  • scripts/example_pruning_with_your_data.py

For notebook integration, see:
  • docs/DESCRIPTOR_PRUNING.md
    """)
    
    # Show options
    quick_reference()
    
    # Show copy-paste code
    notebook_copy_paste_example()
    
    print("\n" + "="*75)
    print("Ready to use! Import and call suggest_descriptor_pruning_from_shap_dict()")
    print("="*75 + "\n")
