"""
Test script for quick_qsar_workflow function.

This script demonstrates the new high-level workflow function that integrates
the complete QSAR modeling pipeline.
"""

import pandas as pd
import numpy as np
import traceback
from pharmatoxai.workflows import quick_qsar_workflow, compare_models_visual

# Generate synthetic test data
def generate_test_data(n_samples=100):
    """Generate synthetic QSAR dataset for testing."""
    np.random.seed(42)
    
    # Generate some simple SMILES (using real molecule patterns)
    simple_smiles = [
        'CCO',  # ethanol
        'CC(C)O',  # isopropanol
        'CCCO',  # propanol
        'CCC(C)O',  # butanol
        'c1ccccc1',  # benzene
        'c1ccccc1O',  # phenol
        'c1ccccc1C',  # toluene
        'CC(=O)O',  # acetic acid
        'CC(=O)N',  # acetamide
        'CCN',  # ethylamine
    ]
    
    # Repeat and vary to get n_samples
    smiles_list = []
    target_list = []
    
    for i in range(n_samples):
        base_smi = simple_smiles[i % len(simple_smiles)]
        smiles_list.append(base_smi)
        
        # Generate synthetic target (simple function of SMILES length + noise)
        target = len(base_smi) * 0.5 + np.random.normal(0, 0.5)
        target_list.append(target)
    
    df = pd.DataFrame({
        'SMILES': smiles_list,
        'Activity': target_list
    })
    
    return df


def test_quick_workflow():
    """Test the quick_qsar_workflow function."""
    print("=" * 70)
    print("Testing quick_qsar_workflow()")
    print("=" * 70)
    
    # Generate test data
    df = generate_test_data(n_samples=100)
    print(f"\nGenerated test dataset: {len(df)} samples")
    print(f"Target range: [{df['Activity'].min():.2f}, {df['Activity'].max():.2f}]")
    
    # Run quick workflow
    try:
        results = quick_qsar_workflow(
            df,
            smiles_col='SMILES',
            target_col='Activity',
            model_type='random_forest',  # Use RF for speed
            test_size=0.2,
            fingerprint_type='morgan',
            fp_radius=2,
            fp_n_bits=512,  # Smaller for faster testing
            tune=False,  # Disable tuning for faster testing
            transform_target=False,
            show_plots=False,  # Disable plots for automated testing
            verbose=True,
        )
        
        print("\n[OK] Workflow completed successfully!")
        print(f"\nResults summary:")
        print(f"  R² = {results['metrics']['r2']:.4f}")
        print(f"  RMSE = {results['metrics']['rmse']:.4f}")
        print(f"  MAE = {results['metrics']['mae']:.4f}")
        
        print(f"\nData shapes:")
        print(f"  X_train: {results['data']['X_train'].shape}")
        print(f"  X_test: {results['data']['X_test'].shape}")
        print(f"  Number of features: {len(results['data']['feature_cols'])}")
        
        print(f"\nModel type: {type(results['model']).__name__}")
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Workflow failed with error: {str(e)}")
        traceback.print_exc()
        return False


def test_compare_models():
    """Test the compare_models_visual function."""
    print("\n" + "=" * 70)
    print("Testing compare_models_visual()")
    print("=" * 70)
    
    # Generate test data
    df = generate_test_data(n_samples=80)
    
    # Quick setup to get data
    from pharmatoxai.curation import standard_smiles
    from pharmatoxai.featurization import generate_fingerprints_dataframe
    from pharmatoxai.splitting import stratified_split
    from pharmatoxai.training import train_qsar_model
    
    df_clean = standard_smiles(df, smiles_col='SMILES', output_col='SMILES_clean', remove_invalid=True)
    df_feat = generate_fingerprints_dataframe(df_clean, smiles_col='SMILES_clean', radius=2, n_bits=512)
    df_feat['Activity'] = df_clean['Activity']
    
    train_idx, test_idx, train_df, test_df = stratified_split(
        df_feat, target_col='Activity', test_size=0.2, n_bins=5, random_state=42
    )
    
    feature_cols = [c for c in df_feat.columns if c.startswith('MorganFP_')]
    X_train = train_df[feature_cols]
    y_train = train_df['Activity']
    X_test = test_df[feature_cols]
    y_test = test_df['Activity']
    
    try:
        # Train multiple models
        print("\nTraining models for comparison...")
        model1 = train_qsar_model(X_train, y_train, model_type='random_forest', tune=False, verbose=False)
        model2 = train_qsar_model(X_train, y_train, model_type='lasso', tune=False, verbose=False)
        
        models_dict = {
            'Random Forest': model1,
            'Lasso': model2,
        }
        
        # Compare models
        comparison = compare_models_visual(
            models_dict, X_test, y_test,
            metrics=['r2', 'rmse', 'mae'],
            show_plot=False  # Disable plot for automated testing
        )
        
        print("\n[OK] Model comparison completed successfully!")
        print(f"\nComparison DataFrame shape: {comparison.shape}")
        print(f"Best model (by R²): {comparison.index[0]}")
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Model comparison failed with error: {str(e)}")
        traceback.print_exc()
        return False


if __name__ == '__main__':
    print("WORKFLOW FUNCTIONS TEST SUITE")
    print("=" * 70)
    
    # Test 1: Quick workflow
    test1_passed = test_quick_workflow()
    
    # Test 2: Model comparison
    test2_passed = test_compare_models()
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"quick_qsar_workflow: {'[OK] PASS' if test1_passed else '[ERROR] FAIL'}")
    print(f"compare_models_visual: {'[OK] PASS' if test2_passed else '[ERROR] FAIL'}")
    print("=" * 70)
    
    if test1_passed and test2_passed:
        print("\n[OK] All tests passed!")
        exit(0)
    else:
        print("\n[ERROR] Some tests failed!")
        exit(1)
