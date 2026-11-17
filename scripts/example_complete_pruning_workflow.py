"""
Complete example showing how to use descriptor pruning with your exact data structure.

This example shows:
1. How you have reg_shap and importance_df
2. How to extract and combine them
3. How to get pruning recommendations
4. How to use the results
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from pharmatoxai.evaluation import (
    suggest_descriptor_pruning,
    suggest_descriptor_pruning_from_shap_dict,
)


# ============================================================================
# EXAMPLE DATA STRUCTURE (matching your format exactly)
# ============================================================================

def create_synthetic_reg_shap():
    """Create a synthetic reg_shap object matching your structure."""
    
    # Create synthetic SHAP feature importance
    features = [
        'RDKit_qed', 'RDKit_VSA_EState3', 'RDKit_VSA_EState4',
        'MorganFP_389', 'RDKit_SMR_VSA10', 'RDKit_VSA_EState5',
        'RDKit_NumAromaticHeterocycles', 'RDKit_PEOE_VSA8',
        'RDKit_PEOE_VSA6', 'RDKit_SMR_VSA1',
    ]
    
    shap_feature_importance = pd.DataFrame({
        'Feature': features,
        'MeanAbsSHAP': [0.2982, 0.1680, 0.1226, 0.0840, 0.0749, 
                        0.0712, 0.0703, 0.0641, 0.0488, 0.0448],
    })
    
    # Create synthetic importance_df
    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': [0.2950, 0.1620, 0.1180, 0.0800, 0.0720,
                       0.0680, 0.0670, 0.0620, 0.0470, 0.0430],
        'Pct': [29.50, 16.20, 11.80, 8.00, 7.20,
                6.80, 6.70, 6.20, 4.70, 4.30],
        'Cumulative_Pct': [29.50, 45.70, 57.50, 65.50, 72.70,
                           79.50, 86.20, 92.40, 97.10, 100.0],
    })
    
    # Create synthetic reg_shap structure
    reg_shap = {
        'explainer': None,  # Not needed for pruning
        'shap_values': np.random.randn(100, len(features)),  # Synthetic
        'feature_importance': shap_feature_importance,  # The important part
        'X_test_used': pd.DataFrame(np.random.randn(100, len(features)), columns=features),
        'actual_model': None,  # Not needed for pruning
        'is_pipeline': False,
    }
    
    return reg_shap, importance_df


# ============================================================================
# ACTUAL USAGE
# ============================================================================

def example_1_method_A_direct(reg_shap, importance_df):
    """
    METHOD A: Using suggest_descriptor_pruning() directly.
    
    Extract the DataFrame and pass it directly.
    """
    print("\n" + "="*80)
    print("METHOD A: Direct usage with suggest_descriptor_pruning()")
    print("="*80)
    
    # Extract SHAP DataFrame from dictionary
    shap_df = reg_shap['feature_importance']
    
    print(f"\nInput data:")
    print(f"  • shap_df shape: {shap_df.shape}, columns: {shap_df.columns.tolist()}")
    print(f"  • importance_df shape: {importance_df.shape}, columns: {importance_df.columns.tolist()}")
    
    # Call suggest_descriptor_pruning
    result = suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method='percentile',
        percentile=25.0,
        verbose=True,
    )
    
    return result


def example_2_method_B_wrapper(reg_shap, importance_df):
    """
    METHOD B: Using the convenience wrapper.
    
    Pass the entire reg_shap dictionary - cleaner and more elegant.
    """
    print("\n" + "="*80)
    print("METHOD B: Using convenience wrapper suggest_descriptor_pruning_from_shap_dict()")
    print("="*80)
    
    print(f"\nInput: reg_shap dictionary (automatically extracts 'feature_importance')")
    
    # Call wrapper - pass entire dictionary
    result = suggest_descriptor_pruning_from_shap_dict(
        shap_dict=reg_shap,
        importance_df=importance_df,
        shap_weight=0.5,
        importance_weight=0.5,
        method='percentile',
        percentile=25.0,
        verbose=True,
    )
    
    return result


def example_3_different_weights(reg_shap, importance_df):
    """
    Example: Give more weight to SHAP (trust it more).
    """
    print("\n" + "="*80)
    print("EXAMPLE: SHAP-Focused (70% SHAP, 30% Importance)")
    print("="*80)
    
    result = suggest_descriptor_pruning_from_shap_dict(
        shap_dict=reg_shap,
        importance_df=importance_df,
        shap_weight=0.7,           # More weight to SHAP
        importance_weight=0.3,
        method='percentile',
        percentile=20.0,           # More conservative
        verbose=True,
    )
    
    return result


def example_4_absolute_threshold(reg_shap, importance_df):
    """
    Example: Use absolute threshold (remove if score < 0.1).
    """
    print("\n" + "="*80)
    print("EXAMPLE: Conservative with Absolute Threshold")
    print("="*80)
    
    result = suggest_descriptor_pruning_from_shap_dict(
        shap_dict=reg_shap,
        importance_df=importance_df,
        method='absolute',
        threshold=0.1,             # Remove if combined_score < 0.1
        verbose=True,
    )
    
    return result


def example_5_workflow(reg_shap, importance_df):
    """
    Complete workflow showing how to use results for model improvement.
    """
    print("\n" + "="*80)
    print("WORKFLOW: From Pruning to Model Improvement")
    print("="*80)
    
    # Step 1: Get recommendations
    print("\n[Step 1/4] Getting pruning recommendations...")
    pruning = suggest_descriptor_pruning_from_shap_dict(
        shap_dict=reg_shap,
        importance_df=importance_df,
        method='percentile',
        percentile=25.0,
        verbose=False,
    )
    
    # Step 2: Extract features
    print("[Step 2/4] Extracting feature lists...")
    features_to_prune = pruning[pruning['Recommendation'] == 'PRUNE']['Feature'].tolist()
    features_to_keep = pruning[pruning['Recommendation'] == 'KEEP']['Feature'].tolist()
    
    print(f"  • Total features: {len(pruning)}")
    print(f"  • Features to REMOVE: {len(features_to_prune)}")
    print(f"  • Features to KEEP: {len(features_to_keep)}")
    
    # Step 3: Show what's being removed
    print(f"\n[Step 3/4] Features recommended for removal:")
    for i, feature in enumerate(features_to_prune, 1):
        score = pruning[pruning['Feature'] == feature]['Combined_Score'].values[0]
        print(f"  {i}. {feature:30s} (score: {score:.4f})")
    
    # Step 4: How to use this for retraining
    print(f"\n[Step 4/4] Next steps:")
    print(f"""
    1. Filter your data:
       X_train_pruned = X_train[{features_to_keep}]
       X_test_pruned = X_test[{features_to_keep}]
    
    2. Retrain model:
       from pharmatoxai.training import train_model
       pruned_model = train_model(X_train_pruned, y_train, model_type='xgboost')
    
    3. Compare performance:
       baseline_score = model.score(X_test, y_test)
       pruned_score = pruned_model.score(X_test_pruned, y_test)
       print(f'Baseline: {{baseline_score:.4f}}')
       print(f'Pruned:   {{pruned_score:.4f}}')
       
    4. Check if acceptable and deploy
    """)
    
    return pruning, features_to_keep, features_to_prune


# ============================================================================
# NOTEBOOK INTEGRATION EXAMPLE
# ============================================================================

def notebook_example():
    """
    Ready-to-use code snippet for your notebook.
    """
    print("\n" + "="*80)
    print("CODE FOR YOUR NOTEBOOK")
    print("="*80)
    
    code = """
# In your notebook, after calculating SHAP and importance:

from pharmatoxai.evaluation import suggest_descriptor_pruning_from_shap_dict

# =========================================================
# GET PRUNING RECOMMENDATIONS
# =========================================================

pruning = suggest_descriptor_pruning_from_shap_dict(
    shap_dict=reg_shap,              # Your SHAP results
    importance_df=importance_df,     # Your importance results
    shap_weight=0.5,                 # 50% weight to SHAP
    importance_weight=0.5,           # 50% weight to importance
    method='percentile',
    percentile=25.0,                 # Remove bottom 25%
)

# =========================================================
# INSPECT RESULTS
# =========================================================

# Full table
print(pruning)

# Just the recommendations
print(pruning[['Feature', 'SHAP_Score', 'Importance_Score', 'Combined_Score', 'Recommendation']])

# Count by recommendation
print(pruning['Recommendation'].value_counts())

# =========================================================
# EXTRACT FEATURES FOR RETRAINING
# =========================================================

features_to_prune = pruning[pruning['Recommendation'] == 'PRUNE']['Feature'].tolist()
features_to_keep = pruning[pruning['Recommendation'] != 'PRUNE']['Feature'].tolist()

print(f"Remove: {len(features_to_prune)} features")
print(f"Keep:   {len(features_to_keep)} features")

# =========================================================
# PREPARE DATA AND RETRAIN (OPTIONAL)
# =========================================================

X_train_pruned = X_train[features_to_keep]
X_test_pruned = X_test[features_to_keep]

# from pharmatoxai.training import train_model
# pruned_model = train_model(X_train_pruned, y_train)

# Compare performance
# baseline = model.score(X_test, y_test)
# pruned = pruned_model.score(X_test_pruned, y_test)
# print(f"Baseline: {baseline:.4f}, Pruned: {pruned:.4f}")
    """
    
    print(code)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("DESCRIPTOR PRUNING - COMPLETE WORKING EXAMPLES")
    print("="*80)
    
    # Create synthetic data matching your structure
    print("\nCreating synthetic data matching your structure...")
    reg_shap, importance_df = create_synthetic_reg_shap()
    
    print(f"✓ reg_shap created with keys: {list(reg_shap.keys())}")
    print(f"✓ importance_df shape: {importance_df.shape}")
    
    # Run examples
    print("\n" + "="*80)
    print("RUNNING EXAMPLES")
    print("="*80)
    
    # Example 1: Direct method
    result_a = example_1_method_A_direct(reg_shap, importance_df)
    
    # Example 2: Wrapper method
    result_b = example_2_method_B_wrapper(reg_shap, importance_df)
    
    # Example 3: Different weights
    result_c = example_3_different_weights(reg_shap, importance_df)
    
    # Example 4: Absolute threshold
    result_d = example_4_absolute_threshold(reg_shap, importance_df)
    
    # Example 5: Full workflow
    pruning, keep, remove = example_5_workflow(reg_shap, importance_df)
    
    # Show notebook integration code
    notebook_example()
    
    print("\n" + "="*80)
    print("✓ ALL EXAMPLES COMPLETE")
    print("="*80)
    print("\nReady to use in your notebooks!")
    print("See docs/DESCRIPTOR_PRUNING.md for full documentation")
    print()
