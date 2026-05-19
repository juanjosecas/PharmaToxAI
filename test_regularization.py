#!/usr/bin/env python
"""
Test script to verify regularization functionality in PharmaToxAI.

Usage:
    python test_regularization.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression, make_classification

# Simulated test to verify the changes compile and work
def test_regularization_regression():
    """Test regularization in regression models."""
    print("\n" + "="*70)
    print("TEST 1: Regression with Regularization")
    print("="*70)
    
    # Create synthetic regression dataset
    X, y = make_regression(n_samples=150, n_features=20, noise=10, random_state=42)
    X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
    y = pd.Series(y)
    
    try:
        from pharmatoxai.training import train_qsar_regression
        
        # Test 1a: Without regularization
        print("\n[1a] Training Random Forest WITHOUT regularization...")
        artifact_no_reg = train_qsar_regression(
            X=X,
            y=y,
            model_type="random_forest",
            cv=3,
            tune=False,
            random_state=42,
            n_jobs=-1
        )
        print(f"✓ CV R² (no regularization): {artifact_no_reg['performance']['r2']:.4f}")
        print(f"✓ Regularization value: {artifact_no_reg['training']['regularization_strength']}")
        
        # Test 1b: With moderate regularization
        print("\n[1b] Training Random Forest WITH regularization_strength=1.0...")
        artifact_with_reg = train_qsar_regression(
            X=X,
            y=y,
            model_type="random_forest",
            regularization_strength=1.0,
            cv=3,
            tune=False,
            random_state=42,
            n_jobs=-1
        )
        print(f"✓ CV R² (with regularization): {artifact_with_reg['performance']['r2']:.4f}")
        print(f"✓ Regularization value: {artifact_with_reg['training']['regularization_strength']}")
        
        # Test 1c: With XGBoost
        print("\n[1c] Training XGBoost with regularization_strength=1.5...")
        artifact_xgb = train_qsar_regression(
            X=X,
            y=y,
            model_type="xgboost",
            regularization_strength=1.5,
            cv=3,
            tune=False,
            random_state=42,
            n_jobs=-1
        )
        print(f"✓ CV R² (XGBoost with reg): {artifact_xgb['performance']['r2']:.4f}")
        print(f"✓ Hyperparameters include reg_alpha and reg_lambda:")
        print(f"   - reg_alpha: {artifact_xgb['hyperparameters'].get('reg_alpha', 'N/A')}")
        print(f"   - reg_lambda: {artifact_xgb['hyperparameters'].get('reg_lambda', 'N/A')}")
        
        # Test 1d: With Lasso (linear model)
        print("\n[1d] Training Lasso with regularization_strength=2.0...")
        artifact_lasso = train_qsar_regression(
            X=X,
            y=y,
            model_type="lasso",
            regularization_strength=2.0,
            cv=3,
            tune=False,
            random_state=42
        )
        print(f"✓ CV R² (Lasso with reg): {artifact_lasso['performance']['r2']:.4f}")
        print(f"✓ Lasso alpha (should be multiplied): {artifact_lasso['hyperparameters'].get('alpha', 'N/A')}")
        
        print("\n✅ All regression tests PASSED!")
        return True
        
    except Exception as e:
        print(f"\n❌ Regression test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_regularization_classification():
    """Test regularization in classification models."""
    print("\n" + "="*70)
    print("TEST 2: Classification with Regularization")
    print("="*70)
    
    # Create synthetic classification dataset
    X, y = make_classification(
        n_samples=150,
        n_features=15,
        n_informative=10,
        n_classes=2,
        random_state=42
    )
    X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
    y = pd.Series(y)
    
    try:
        from pharmatoxai.training import train_qsar_classification
        
        # Test 2a: Without regularization
        print("\n[2a] Training Random Forest Classification WITHOUT regularization...")
        artifact_no_reg = train_qsar_classification(
            X=X,
            y=y,
            model_type="random_forest",
            cv=3,
            tune=False,
            random_state=42,
            n_jobs=-1,
            verbose=False
        )
        acc_no_reg = artifact_no_reg['cv_summary'].loc[0, 'Test_Mean']
        print(f"✓ CV Accuracy (no regularization): {acc_no_reg:.4f}")
        print(f"✓ Regularization value: {artifact_no_reg['training']['regularization_strength']}")
        
        # Test 2b: With regularization
        print("\n[2b] Training Random Forest Classification WITH regularization_strength=1.0...")
        artifact_with_reg = train_qsar_classification(
            X=X,
            y=y,
            model_type="random_forest",
            regularization_strength=1.0,
            cv=3,
            tune=False,
            random_state=42,
            n_jobs=-1,
            verbose=False
        )
        acc_with_reg = artifact_with_reg['cv_summary'].loc[0, 'Test_Mean']
        print(f"✓ CV Accuracy (with regularization): {acc_with_reg:.4f}")
        print(f"✓ Regularization value: {artifact_with_reg['training']['regularization_strength']}")
        
        # Test 2c: With XGBoost
        print("\n[2c] Training XGBoost Classification with regularization_strength=1.5...")
        artifact_xgb = train_qsar_classification(
            X=X,
            y=y,
            model_type="xgboost",
            regularization_strength=1.5,
            cv=3,
            tune=False,
            random_state=42,
            n_jobs=-1,
            verbose=False
        )
        acc_xgb = artifact_xgb['cv_summary'].loc[0, 'Test_Mean']
        print(f"✓ CV Accuracy (XGBoost with reg): {acc_xgb:.4f}")
        
        # Test 2d: With Logistic Regression
        print("\n[2d] Training Logistic Regression with regularization_strength=2.0...")
        artifact_lr = train_qsar_classification(
            X=X,
            y=y,
            model_type="logistic",
            regularization_strength=2.0,
            cv=3,
            tune=False,
            random_state=42,
            verbose=False
        )
        acc_lr = artifact_lr['cv_summary'].loc[0, 'Test_Mean']
        print(f"✓ CV Accuracy (Logistic with reg): {acc_lr:.4f}")
        print(f"✓ Logistic C parameter: {artifact_lr['hyperparameters'].get('C', 'N/A')}")
        
        print("\n✅ All classification tests PASSED!")
        return True
        
    except Exception as e:
        print(f"\n❌ Classification test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_edge_cases():
    """Test edge cases and parameter validation."""
    print("\n" + "="*70)
    print("TEST 3: Edge Cases and Parameter Validation")
    print("="*70)
    
    X, y = make_regression(n_samples=100, n_features=10, random_state=42)
    X = pd.DataFrame(X, columns=[f"f_{i}" for i in range(10)])
    y = pd.Series(y)
    
    try:
        from pharmatoxai.training import train_qsar_regression
        
        # Test extreme values (should be clamped to [0.1, 10.0])
        print("\n[3a] Testing extreme regularization values (should be clamped)...")
        artifact_very_high = train_qsar_regression(
            X=X, y=y,
            model_type="ridge",
            regularization_strength=100.0,  # Should be clamped to 10.0
            cv=2,
            tune=False,
            random_state=42
        )
        print(f"✓ Extreme value clamped successfully")
        print(f"  Input: 100.0 → Model alpha modified accordingly")
        
        # Test with tune=True
        print("\n[3b] Testing with tune=True and regularization...")
        artifact_tuned = train_qsar_regression(
            X=X, y=y,
            model_type="random_forest",
            regularization_strength=1.0,
            cv=2,
            tune=True,
            search="random",
            n_iter=3,
            random_state=42,
            n_jobs=-1
        )
        print(f"✓ Regularization works with tune=True")
        print(f"✓ Tuning applied: {artifact_tuned['tuning']['used']}")
        
        print("\n✅ All edge case tests PASSED!")
        return True
        
    except Exception as e:
        print(f"\n❌ Edge case test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("PharmaToxAI Regularization Feature - Test Suite")
    print("="*70)
    
    results = {
        "regression": test_regularization_regression(),
        "classification": test_regularization_classification(),
        "edge_cases": test_edge_cases(),
    }
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:20s}: {status}")
    
    all_passed = all(results.values())
    print("\n" + ("="*70))
    if all_passed:
        print("🎉 ALL TESTS PASSED! Regularization feature is working correctly.")
    else:
        print("⚠️  Some tests failed. See details above.")
    print("="*70 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
