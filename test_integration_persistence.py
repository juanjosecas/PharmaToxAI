"""
Integration test: Model persistence with PharmaToxAI training functions.

This test validates that the new model_persistence module works correctly
with the existing training functions in PharmaToxAI.
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import tempfile
import shutil

from pharmatoxai import (
    train_regression_model,
    train_classification_model,
    save_model,
    load_model,
)


def test_regression_integration():
    """Test save/load with train_regression_model."""
    print("\n" + "=" * 70)
    print("INTEGRATION TEST: Regression Model Training + Persistence")
    print("=" * 70)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 100
    n_features = 20
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train = pd.Series(np.random.randn(n_samples), name="target")
    
    X_test = pd.DataFrame(
        np.random.randn(50, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(np.random.randn(50), name="target")
    
    print("\n1. Training regression model with PharmaToxAI...")
    # Use PharmaToxAI's train_regression_model function
    model = train_regression_model(
        X_train, y_train,
        model_type='random_forest',
        tune=False,
        verbose=False
    )
    
    print("   ✅ Model trained successfully")
    print(f"   Model type: {type(model).__name__}")
    
    # Make predictions before saving
    pred_before = model.predict(X_test)
    
    # Save the model
    print("\n2. Saving model...")
    temp_dir = tempfile.mkdtemp()
    
    saved_files = save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path=temp_dir,
        model_name="test_integration_regression"
    )
    
    print(f"   ✅ Model saved to: {temp_dir}/test_integration_regression")
    
    # Load the model
    print("\n3. Loading model...")
    loaded = load_model(
        f"{temp_dir}/test_integration_regression",
        load_data=True,
        verbose=False
    )
    
    print("   ✅ Model loaded successfully")
    
    # Make predictions after loading
    pred_after = loaded['model'].predict(loaded['X_test'])
    
    # Verify predictions match
    print("\n4. Verifying predictions...")
    prediction_match = np.allclose(pred_before, pred_after)
    
    if prediction_match:
        print("   ✅ Predictions match exactly!")
    else:
        print("   ❌ Predictions don't match")
        return False
    
    # Clean up
    shutil.rmtree(temp_dir)
    print("\n✅ Integration test PASSED: Regression")
    
    return True


def test_classification_integration():
    """Test save/load with train_classification_model."""
    print("\n" + "=" * 70)
    print("INTEGRATION TEST: Classification Model Training + Persistence")
    print("=" * 70)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 100
    n_features = 20
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train = pd.Series(np.random.randint(0, 2, n_samples), name="target")
    
    X_test = pd.DataFrame(
        np.random.randn(50, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(np.random.randint(0, 2, 50), name="target")
    
    print("\n1. Training classification model with PharmaToxAI...")
    # Use PharmaToxAI's train_classification_model function
    model = train_classification_model(
        X_train, y_train,
        model_type='random_forest',
        tune=False,
        random_state=42
    )
    
    print("   ✅ Model trained successfully")
    print(f"   Model type: {type(model).__name__}")
    
    # Make predictions before saving
    pred_before = model.predict(X_test)
    
    # Save the model
    print("\n2. Saving model...")
    temp_dir = tempfile.mkdtemp()
    
    saved_files = save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path=temp_dir,
        model_name="test_integration_classification",
        task_type="classification"
    )
    
    print(f"   ✅ Model saved to: {temp_dir}/test_integration_classification")
    
    # Load the model
    print("\n3. Loading model...")
    loaded = load_model(
        f"{temp_dir}/test_integration_classification",
        load_data=True,
        verbose=False
    )
    
    print("   ✅ Model loaded successfully")
    
    # Make predictions after loading
    pred_after = loaded['model'].predict(loaded['X_test'])
    
    # Verify predictions match
    print("\n4. Verifying predictions...")
    prediction_match = np.array_equal(pred_before, pred_after)
    
    if prediction_match:
        print("   ✅ Predictions match exactly!")
    else:
        print("   ❌ Predictions don't match")
        return False
    
    # Clean up
    shutil.rmtree(temp_dir)
    print("\n✅ Integration test PASSED: Classification")
    
    return True


def run_integration_tests():
    """Run all integration tests."""
    print("\n" + "=" * 70)
    print("MODEL PERSISTENCE INTEGRATION TESTS")
    print("=" * 70)
    
    results = []
    
    # Test regression
    try:
        result = test_regression_integration()
        results.append(("Regression Integration", "PASS" if result else "FAIL"))
    except Exception as e:
        print(f"\n❌ Regression integration test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        results.append(("Regression Integration", "FAIL"))
    
    # Test classification
    try:
        result = test_classification_integration()
        results.append(("Classification Integration", "PASS" if result else "FAIL"))
    except Exception as e:
        print(f"\n❌ Classification integration test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        results.append(("Classification Integration", "FAIL"))
    
    # Print summary
    print("\n" + "=" * 70)
    print("INTEGRATION TEST SUMMARY")
    print("=" * 70)
    
    for test_name, result in results:
        status = "✅" if result == "PASS" else "❌"
        print(f"{status} {test_name}: {result}")
    
    passed = sum(1 for _, result in results if result == "PASS")
    total = len(results)
    
    print(f"\nPassed: {passed}/{total}")
    print("=" * 70)
    
    return passed == total


if __name__ == "__main__":
    success = run_integration_tests()
    exit(0 if success else 1)
