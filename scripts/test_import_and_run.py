#!/usr/bin/env python
"""
Test script to verify PharmaToxAI imports and basic regression/classification workflows.

This script tests:
1. All core module imports
2. Basic regression workflow
3. Basic classification workflow
"""
import sys
import traceback
import numpy as np
import pandas as pd


def test_imports():
    """Test that all core modules can be imported."""
    print("=" * 70)
    print("TEST 1: Module Imports")
    print("=" * 70)
    
    modules_to_test = [
        'pharmatoxai',
        'pharmatoxai.data_io',
        'pharmatoxai.curation',
        'pharmatoxai.featurization',
        'pharmatoxai.feature_cleaning',
        'pharmatoxai.alerts',
        'pharmatoxai.splitting',
        'pharmatoxai.training',
        'pharmatoxai.evaluation',
        'pharmatoxai.eda',
        'pharmatoxai.workflows',
        'pharmatoxai.discretization',
        'pharmatoxai.nn_models',
        'pharmatoxai.nn_training',
    ]
    
    failed_imports = []
    
    for module_name in modules_to_test:
        try:
            __import__(module_name)
            print(f"  [OK] {module_name}")
        except Exception as e:
            print(f"  [ERROR] {module_name}: {str(e)}")
            failed_imports.append(module_name)
    
    if failed_imports:
        print(f"\n[ERROR] {len(failed_imports)} module(s) failed to import")
        return False
    else:
        print("\n[OK] All modules imported successfully")
        return True


def generate_regression_data(n_samples=100, random_state=42):
    """Generate synthetic regression dataset."""
    np.random.seed(random_state)
    
    # Generate simple SMILES for testing
    simple_smiles = [
        'CCO',          # ethanol
        'CC(C)O',       # isopropanol
        'CCCO',         # propanol
        'CCC(C)O',      # butanol
        'c1ccccc1',     # benzene
        'c1ccccc1O',    # phenol
        'c1ccccc1C',    # toluene
        'CC(=O)O',      # acetic acid
        'CC(=O)N',      # acetamide
        'CCN',          # ethylamine
    ]
    
    smiles_list = []
    target_list = []
    
    for i in range(n_samples):
        base_smi = simple_smiles[i % len(simple_smiles)]
        smiles_list.append(base_smi)
        
        # Generate synthetic continuous target
        target = len(base_smi) * 0.5 + np.random.normal(0, 0.5)
        target_list.append(target)
    
    df = pd.DataFrame({
        'SMILES': smiles_list,
        'Activity': target_list
    })
    
    return df


def generate_classification_data(n_samples=100, random_state=42):
    """Generate synthetic classification dataset."""
    np.random.seed(random_state)
    
    # Generate simple SMILES for testing
    simple_smiles = [
        'CCO',          # ethanol
        'CC(C)O',       # isopropanol
        'CCCO',         # propanol
        'CCC(C)O',      # butanol
        'c1ccccc1',     # benzene
        'c1ccccc1O',    # phenol
        'c1ccccc1C',    # toluene
        'CC(=O)O',      # acetic acid
        'CC(=O)N',      # acetamide
        'CCN',          # ethylamine
    ]
    
    smiles_list = []
    target_list = []
    
    for i in range(n_samples):
        base_smi = simple_smiles[i % len(simple_smiles)]
        smiles_list.append(base_smi)
        
        # Generate binary classification target based on molecule length
        target = 'active' if len(base_smi) > 6 else 'inactive'
        target_list.append(target)
    
    df = pd.DataFrame({
        'SMILES': smiles_list,
        'Activity': target_list
    })
    
    return df


def test_regression_workflow():
    """Test a complete regression workflow."""
    print("\n" + "=" * 70)
    print("TEST 2: Regression Workflow")
    print("=" * 70)
    
    try:
        from pharmatoxai.curation import standard_smiles
        from pharmatoxai.featurization import generate_fingerprints_dataframe
        from pharmatoxai.splitting import stratified_split
        from pharmatoxai.training import train_qsar_model
        from pharmatoxai.evaluation import evaluate_regression
        
        # Generate test data
        print("\n[1/5] Generating synthetic regression data...")
        df = generate_regression_data(n_samples=80)
        print(f"  [OK] Generated {len(df)} samples")
        print(f"  Target range: [{df['Activity'].min():.2f}, {df['Activity'].max():.2f}]")
        
        # Standardize SMILES
        print("\n[2/5] Standardizing SMILES...")
        df_clean = standard_smiles(
            df, 
            smiles_col='SMILES', 
            output_col='SMILES_clean',
            remove_invalid=True
        )
        print(f"  [OK] Valid SMILES: {len(df_clean)}/{len(df)}")
        
        # Generate fingerprints
        print("\n[3/5] Generating fingerprints...")
        df_feat = generate_fingerprints_dataframe(
            df_clean,
            smiles_col='SMILES_clean',
            radius=2,
            n_bits=512
        )
        df_feat['Activity'] = df_clean['Activity']
        print(f"  [OK] Generated {df_feat.shape[1]-1} features")
        
        # Split data
        print("\n[4/5] Splitting data...")
        train_idx, test_idx, train_df, test_df = stratified_split(
            df_feat,
            target_col='Activity',
            test_size=0.2,
            n_bins=5,
            random_state=42
        )
        
        feature_cols = [c for c in df_feat.columns if c.startswith('MorganFP_')]
        X_train = train_df[feature_cols]
        y_train = train_df['Activity']
        X_test = test_df[feature_cols]
        y_test = test_df['Activity']
        
        print(f"  [OK] Train: {len(X_train)} samples")
        print(f"  [OK] Test: {len(X_test)} samples")
        
        # Train model
        print("\n[5/5] Training regression model...")
        model = train_qsar_model(
            X_train, 
            y_train,
            model_type='random_forest',
            tune=False,
            verbose=False
        )
        print(f"  [OK] Model trained: {type(model).__name__}")
        
        # Evaluate
        print("\nEvaluating model...")
        y_pred = model.predict(X_test)
        metrics = evaluate_regression(y_test, y_pred)
        
        print(f"\nRegression Metrics:")
        print(f"  R2: {metrics['r2']:.4f}")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        
        print("\n[OK] Regression workflow completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Regression workflow failed: {str(e)}")
        traceback.print_exc()
        return False


def test_classification_workflow():
    """Test a complete classification workflow."""
    print("\n" + "=" * 70)
    print("TEST 3: Classification Workflow")
    print("=" * 70)
    
    try:
        from pharmatoxai.curation import standard_smiles
        from pharmatoxai.featurization import generate_fingerprints_dataframe
        from pharmatoxai.splitting import stratified_split_classification
        from pharmatoxai.training import train_classification_model
        from pharmatoxai.evaluation import evaluate_classification
        
        # Generate test data
        print("\n[1/5] Generating synthetic classification data...")
        df = generate_classification_data(n_samples=80)
        print(f"  [OK] Generated {len(df)} samples")
        print(f"  Classes: {df['Activity'].value_counts().to_dict()}")
        
        # Standardize SMILES
        print("\n[2/5] Standardizing SMILES...")
        df_clean = standard_smiles(
            df, 
            smiles_col='SMILES', 
            output_col='SMILES_clean',
            remove_invalid=True
        )
        print(f"  [OK] Valid SMILES: {len(df_clean)}/{len(df)}")
        
        # Generate fingerprints
        print("\n[3/5] Generating fingerprints...")
        df_feat = generate_fingerprints_dataframe(
            df_clean,
            smiles_col='SMILES_clean',
            radius=2,
            n_bits=512
        )
        df_feat['Activity'] = df_clean['Activity']
        print(f"  [OK] Generated {df_feat.shape[1]-1} features")
        
        # Split data
        print("\n[4/5] Splitting data...")
        train_idx, test_idx, train_df, test_df = stratified_split_classification(
            df_feat,
            target_col='Activity',
            test_size=0.2,
            random_state=42
        )
        
        feature_cols = [c for c in df_feat.columns if c.startswith('MorganFP_')]
        X_train = train_df[feature_cols]
        y_train = train_df['Activity']
        X_test = test_df[feature_cols]
        y_test = test_df['Activity']
        
        print(f"  [OK] Train: {len(X_train)} samples")
        print(f"  [OK] Test: {len(X_test)} samples")
        
        # Train model
        print("\n[5/5] Training classification model...")
        model = train_classification_model(
            X_train, 
            y_train,
            model_type='random_forest',
            tune=False,
            verbose=False
        )
        print(f"  [OK] Model trained: {type(model).__name__}")
        
        # Evaluate
        print("\nEvaluating model...")
        y_pred = model.predict(X_test)
        metrics = evaluate_classification(y_test, y_pred)
        
        print(f"\nClassification Metrics:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
        
        print("\n[OK] Classification workflow completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Classification workflow failed: {str(e)}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("PHARMATOXAI REGRESSION AND CLASSIFICATION TEST SUITE")
    print("=" * 70)
    
    # Test 1: Imports
    test1_passed = test_imports()
    
    # Test 2: Regression
    test2_passed = test_regression_workflow()
    
    # Test 3: Classification
    test3_passed = test_classification_workflow()
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Module Imports:          {'[OK] PASS' if test1_passed else '[ERROR] FAIL'}")
    print(f"Regression Workflow:     {'[OK] PASS' if test2_passed else '[ERROR] FAIL'}")
    print(f"Classification Workflow: {'[OK] PASS' if test3_passed else '[ERROR] FAIL'}")
    print("=" * 70)
    
    if test1_passed and test2_passed and test3_passed:
        print("\n[OK] All tests passed!")
        return 0
    else:
        print("\n[ERROR] Some tests failed!")
        return 1


if __name__ == '__main__':
    sys.exit(main())
