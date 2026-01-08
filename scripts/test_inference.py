"""
Test suite for inference module.

Tests prediction capabilities for both regression and classification models.
"""

import os
import shutil
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Import pharmatoxai functions
from src.pharmatoxai.model_persistence import save_model
from src.pharmatoxai.inference import (
    predict,
    batch_predict,
    load_and_predict,
    predict_with_uncertainty,
    get_model_info,
    validate_features,
    load_ensemble_models,
    predict_ensemble,
    predict_ensemble_classification,
    evaluate_ensemble,
)


def setup_test_models():
    """Create and save test models for inference testing."""
    print("\n" + "=" * 70)
    print("SETUP: Creating test models")
    print("=" * 70)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 200
    n_features = 10
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train_reg = pd.Series(
        2 * X_train["feature_0"] - X_train["feature_1"] + np.random.randn(n_samples) * 0.3,
        name="target"
    )
    y_train_clf = pd.Series(
        (X_train["feature_0"] + X_train["feature_1"] > 0).astype(int),
        name="class"
    )
    
    X_test = pd.DataFrame(
        np.random.randn(50, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test_reg = pd.Series(
        2 * X_test["feature_0"] - X_test["feature_1"] + np.random.randn(50) * 0.3,
        name="target"
    )
    y_test_clf = pd.Series(
        (X_test["feature_0"] + X_test["feature_1"] > 0).astype(int),
        name="class"
    )
    
    # Train regression model
    print("\n1. Training regression model...")
    reg_model = RandomForestRegressor(n_estimators=50, random_state=42, max_depth=5)
    reg_model.fit(X_train, y_train_reg)
    
    # Save regression model
    output_dir = "/tmp/test_inference_models"
    save_model(
        model=reg_model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_reg,
        y_test=y_test_reg,
        output_path=output_dir,
        model_name="test_regression",
        task_type="regression",
    )
    print("   ✅ Regression model saved")
    
    # Train classification model
    print("\n2. Training classification model...")
    clf_model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
    clf_model.fit(X_train, y_train_clf)
    
    # Save classification model
    save_model(
        model=clf_model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_clf,
        y_test=y_test_clf,
        output_path=output_dir,
        model_name="test_classification",
        task_type="classification",
    )
    print("   ✅ Classification model saved")
    
    return output_dir, X_test, y_test_reg, y_test_clf


def test_basic_predict_regression(model_dir, X_test):
    """Test basic prediction with regression model."""
    print("\n" + "=" * 70)
    print("TEST: Basic Regression Prediction")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_regression")
    
    # Make predictions
    predictions = predict(
        model_path=model_path,
        X_new=X_test,
        verbose=True,
    )
    
    print(f"\n✅ Generated {len(predictions)} predictions")
    print(f"   Prediction range: [{predictions.min():.2f}, {predictions.max():.2f}]")
    print(f"   First 5 predictions: {predictions[:5]}")
    
    assert len(predictions) == len(X_test), "Number of predictions doesn't match input"
    assert predictions.dtype in [np.float32, np.float64], "Predictions should be float"
    
    return True


def test_basic_predict_classification(model_dir, X_test):
    """Test basic prediction with classification model."""
    print("\n" + "=" * 70)
    print("TEST: Basic Classification Prediction")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_classification")
    
    # Make predictions without probabilities
    predictions = predict(
        model_path=model_path,
        X_new=X_test,
        return_proba=False,
        verbose=True,
    )
    
    print(f"\n✅ Generated {len(predictions)} class predictions")
    print(f"   Unique classes: {np.unique(predictions)}")
    print(f"   First 5 predictions: {predictions[:5]}")
    
    assert len(predictions) == len(X_test), "Number of predictions doesn't match input"
    
    return True


def test_predict_with_probabilities(model_dir, X_test):
    """Test classification prediction with probabilities."""
    print("\n" + "=" * 70)
    print("TEST: Classification with Probabilities")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_classification")
    
    # Make predictions with probabilities
    predictions, probabilities = predict(
        model_path=model_path,
        X_new=X_test,
        return_proba=True,
        verbose=True,
    )
    
    print(f"\n✅ Generated predictions and probabilities")
    print(f"   Probability shape: {probabilities.shape}")
    print(f"   First sample probabilities: {probabilities[0]}")
    print(f"   Probability sums to 1: {np.allclose(probabilities.sum(axis=1), 1.0)}")
    
    assert probabilities is not None, "Probabilities should not be None"
    assert probabilities.shape[0] == len(X_test), "Wrong number of probability predictions"
    assert probabilities.shape[1] == 2, "Should have 2 class probabilities for binary"
    assert np.allclose(probabilities.sum(axis=1), 1.0), "Probabilities should sum to 1"
    
    return True


def test_batch_predict(model_dir, X_test):
    """Test batch prediction on multiple datasets."""
    print("\n" + "=" * 70)
    print("TEST: Batch Prediction")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_regression")
    
    # Split test data into batches
    batch_size = 15
    batches = [
        X_test.iloc[i:i+batch_size] 
        for i in range(0, len(X_test), batch_size)
    ]
    
    print(f"\nCreated {len(batches)} batches")
    for i, batch in enumerate(batches):
        print(f"   Batch {i+1}: {len(batch)} samples")
    
    # Test concatenated predictions
    print("\n1. Testing concatenated predictions...")
    predictions_concat = batch_predict(
        model_path=model_path,
        X_list=batches,
        aggregate="concat",
        verbose=True,
    )
    
    print(f"   ✅ Concatenated predictions: {len(predictions_concat)} samples")
    
    # Test separate predictions
    print("\n2. Testing separate predictions...")
    predictions_separate = batch_predict(
        model_path=model_path,
        X_list=batches,
        aggregate="separate",
        verbose=True,
    )
    
    print(f"   ✅ Separate predictions: {len(predictions_separate)} arrays")
    
    assert len(predictions_concat) == len(X_test), "Concatenated length mismatch"
    assert len(predictions_separate) == len(batches), "Wrong number of separate arrays"
    
    return True


def test_load_and_predict_with_metrics(model_dir, X_test, y_test):
    """Test load_and_predict with metric calculation."""
    print("\n" + "=" * 70)
    print("TEST: Load and Predict with Metrics")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_regression")
    
    # Create temporary CSV file
    test_data = X_test.copy()
    test_data["target"] = y_test
    temp_csv = "/tmp/test_data.csv"
    test_data.to_csv(temp_csv, index=False)
    
    # Load and predict with metrics
    result = load_and_predict(
        model_path=model_path,
        data_path=temp_csv,
        target_col="target",
        return_metrics=True,
        verbose=True,
    )
    
    print(f"\n✅ Load and predict completed")
    print(f"   Keys in result: {list(result.keys())}")
    
    if "metrics" in result:
        print(f"   Metrics:")
        for metric, value in result["metrics"].items():
            print(f"     - {metric}: {value:.4f}")
    
    # Clean up
    os.remove(temp_csv)
    
    assert "predictions" in result, "Missing predictions in result"
    assert "metrics" in result, "Missing metrics in result"
    assert "r2" in result["metrics"], "Missing R² metric"
    
    return True


def test_predict_with_uncertainty(model_dir, X_test):
    """Test uncertainty estimation for ensemble models."""
    print("\n" + "=" * 70)
    print("TEST: Prediction with Uncertainty")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_regression")
    
    result = predict_with_uncertainty(
        model_path=model_path,
        X_new=X_test,
        verbose=True,
    )
    
    print(f"\n✅ Uncertainty estimation completed")
    print(f"   Keys in result: {list(result.keys())}")
    print(f"   First prediction: {result['predictions'][0]:.4f}")
    print(f"   First std: {result['std'][0]:.4f}")
    print(f"   First 95% CI: [{result['lower_bound'][0]:.4f}, {result['upper_bound'][0]:.4f}]")
    
    assert "predictions" in result, "Missing predictions"
    assert "std" in result, "Missing standard deviations"
    assert "lower_bound" in result, "Missing lower bound"
    assert "upper_bound" in result, "Missing upper bound"
    assert len(result["predictions"]) == len(X_test), "Wrong number of predictions"
    
    return True


def test_get_model_info(model_dir):
    """Test retrieving model information."""
    print("\n" + "=" * 70)
    print("TEST: Get Model Info")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_regression")
    
    info = get_model_info(model_path, verbose=True)
    
    print(f"\n✅ Model info retrieved")
    print(f"   Info keys: {list(info.keys())}")
    
    assert "model_name" in info, "Missing model_name"
    assert "task_type" in info, "Missing task_type"
    assert info["task_type"] == "regression", "Wrong task type"
    
    return True


def test_validate_features(model_dir, X_test):
    """Test feature validation."""
    print("\n" + "=" * 70)
    print("TEST: Validate Features")
    print("=" * 70)
    
    model_path = os.path.join(model_dir, "test_regression")
    
    # Test with correct features
    print("\n1. Testing with correct features...")
    validation = validate_features(
        model_path=model_path,
        X_new=X_test,
        raise_error=False,
    )
    
    print(f"   Valid: {validation['valid']}")
    print(f"   Message: {validation['message']}")
    
    assert validation["valid"], "Should be valid with correct features"
    
    # Test with missing features
    print("\n2. Testing with missing features...")
    X_missing = X_test.drop(columns=["feature_0", "feature_1"])
    
    validation_missing = validate_features(
        model_path=model_path,
        X_new=X_missing,
        raise_error=False,
    )
    
    print(f"   Valid: {validation_missing['valid']}")
    print(f"   Missing features: {validation_missing['missing_features']}")
    print(f"   Message: {validation_missing['message']}")
    
    assert not validation_missing["valid"], "Should be invalid with missing features"
    assert len(validation_missing["missing_features"]) == 2, "Should detect 2 missing features"
    
    # Test with extra features
    print("\n3. Testing with extra features...")
    X_extra = X_test.copy()
    X_extra["extra_feature"] = np.random.randn(len(X_test))
    
    validation_extra = validate_features(
        model_path=model_path,
        X_new=X_extra,
        raise_error=False,
    )
    
    print(f"   Valid: {validation_extra['valid']}")
    print(f"   Extra features: {validation_extra['extra_features']}")
    print(f"   Message: {validation_extra['message']}")
    
    assert validation_extra["valid"], "Should still be valid with extra features"
    assert len(validation_extra["extra_features"]) == 1, "Should detect 1 extra feature"
    
    return True


def test_ensemble_regression(model_dir, X_test, y_test_reg):
    """Test ensemble inference for regression."""
    print("\n" + "=" * 70)
    print("TEST: Ensemble Regression Inference")
    print("=" * 70)
    
    # Create additional models for ensemble
    print("\n1. Creating additional models for ensemble...")
    from sklearn.ensemble import GradientBoostingRegressor
    
    # Prepare training data
    np.random.seed(42)
    n_samples = 200
    n_features = 10
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train_reg = pd.Series(
        2 * X_train["feature_0"] - X_train["feature_1"] + np.random.randn(n_samples) * 0.3,
        name="target"
    )
    
    # Train second model
    model_2 = GradientBoostingRegressor(n_estimators=50, random_state=42, max_depth=3)
    model_2.fit(X_train, y_train_reg)
    
    save_model(
        model=model_2,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_reg,
        y_test=y_test_reg,
        output_path=model_dir,
        model_name="test_regression_2",
        task_type="regression",
    )
    print("   ✅ Second regression model saved")
    
    # Load ensemble
    print("\n2. Loading ensemble...")
    model_paths = [
        os.path.join(model_dir, "test_regression"),
        os.path.join(model_dir, "test_regression_2"),
    ]
    
    ensemble = load_ensemble_models(model_paths, verbose=True)
    
    assert ensemble["n_models"] == 2, "Should have 2 models"
    assert ensemble["task_type"] == "regression", "Should be regression"
    
    # Make ensemble predictions
    print("\n3. Making ensemble predictions...")
    result = predict_ensemble(
        ensemble=ensemble,
        X_new=X_test,
        aggregation="mean",
        return_uncertainty=True,
        verbose=True,
    )
    
    assert "predictions" in result, "Missing predictions"
    assert "std" in result, "Missing std"
    assert "model_agreement" in result, "Missing agreement"
    
    print(f"\n   ✅ Ensemble predictions generated")
    print(f"      Mean prediction: {np.mean(result['predictions']):.4f}")
    print(f"      Mean uncertainty: {np.mean(result['std']):.4f}")
    
    # Evaluate ensemble
    print("\n4. Evaluating ensemble...")
    evaluation = evaluate_ensemble(
        ensemble=ensemble,
        X_test=X_test,
        y_test=y_test_reg,
        verbose=False,
    )
    
    assert "ensemble_metrics" in evaluation, "Missing ensemble metrics"
    assert "individual_metrics" in evaluation, "Missing individual metrics"
    
    print(f"   ✅ Ensemble evaluation completed")
    print(f"      Ensemble R²: {evaluation['ensemble_metrics']['r2']:.4f}")
    
    return True


def test_ensemble_classification(model_dir, X_test, y_test_clf):
    """Test ensemble inference for classification."""
    print("\n" + "=" * 70)
    print("TEST: Ensemble Classification Inference")
    print("=" * 70)
    
    # Create additional classification model
    print("\n1. Creating additional classification model...")
    from sklearn.ensemble import GradientBoostingClassifier
    
    np.random.seed(42)
    n_samples = 200
    n_features = 10
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train_clf = pd.Series(
        (X_train["feature_0"] + X_train["feature_1"] > 0).astype(int),
        name="class"
    )
    
    model_2 = GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=3)
    model_2.fit(X_train, y_train_clf)
    
    save_model(
        model=model_2,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_clf,
        y_test=y_test_clf,
        output_path=model_dir,
        model_name="test_classification_2",
        task_type="classification",
    )
    print("   ✅ Second classification model saved")
    
    # Load ensemble
    print("\n2. Loading classification ensemble...")
    model_paths = [
        os.path.join(model_dir, "test_classification"),
        os.path.join(model_dir, "test_classification_2"),
    ]
    
    ensemble = load_ensemble_models(model_paths, verbose=True)
    
    assert ensemble["n_models"] == 2, "Should have 2 models"
    assert ensemble["task_type"] == "classification", "Should be classification"
    
    # Make ensemble predictions
    print("\n3. Making classification ensemble predictions...")
    result = predict_ensemble_classification(
        ensemble=ensemble,
        X_new=X_test,
        return_proba=True,
        voting="soft",
        verbose=True,
    )
    
    assert "predictions" in result, "Missing predictions"
    assert "probabilities" in result, "Missing probabilities"
    assert "prediction_entropy" in result, "Missing entropy"
    
    print(f"\n   ✅ Ensemble predictions generated")
    print(f"      Mean entropy: {np.mean(result['prediction_entropy']):.4f}")
    
    # Evaluate ensemble
    print("\n4. Evaluating classification ensemble...")
    evaluation = evaluate_ensemble(
        ensemble=ensemble,
        X_test=X_test,
        y_test=y_test_clf,
        verbose=False,
    )
    
    assert "ensemble_metrics" in evaluation, "Missing ensemble metrics"
    print(f"   ✅ Ensemble evaluation completed")
    print(f"      Ensemble accuracy: {evaluation['ensemble_metrics']['accuracy']:.4f}")
    
    return True


def cleanup_test_models(model_dir):
    """Clean up test models."""
    print("\n" + "=" * 70)
    print("CLEANUP: Removing test models")
    print("=" * 70)
    
    if os.path.exists(model_dir):
        shutil.rmtree(model_dir)
        print(f"✅ Removed: {model_dir}")


def run_all_tests():
    """Run all inference tests."""
    print("\n" + "=" * 70)
    print("RUNNING INFERENCE MODULE TESTS")
    print("=" * 70)
    
    # Setup
    try:
        model_dir, X_test, y_test_reg, y_test_clf = setup_test_models()
    except Exception as e:
        print(f"\n❌ Setup failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    tests = [
        ("Basic Regression Prediction", lambda: test_basic_predict_regression(model_dir, X_test)),
        ("Basic Classification Prediction", lambda: test_basic_predict_classification(model_dir, X_test)),
        ("Classification with Probabilities", lambda: test_predict_with_probabilities(model_dir, X_test)),
        ("Batch Prediction", lambda: test_batch_predict(model_dir, X_test)),
        ("Load and Predict with Metrics", lambda: test_load_and_predict_with_metrics(model_dir, X_test, y_test_reg)),
        ("Prediction with Uncertainty", lambda: test_predict_with_uncertainty(model_dir, X_test)),
        ("Get Model Info", lambda: test_get_model_info(model_dir)),
        ("Validate Features", lambda: test_validate_features(model_dir, X_test)),
        ("Ensemble Regression", lambda: test_ensemble_regression(model_dir, X_test, y_test_reg)),
        ("Ensemble Classification", lambda: test_ensemble_classification(model_dir, X_test, y_test_clf)),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, "PASS" if success else "FAIL"))
        except Exception as e:
            print(f"\n❌ Test failed: {test_name}")
            print(f"   Error: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append((test_name, "FAIL"))
    
    # Cleanup
    try:
        cleanup_test_models(model_dir)
    except Exception as e:
        print(f"\n⚠️  Cleanup warning: {str(e)}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    for test_name, result in results:
        status_symbol = "✅" if result == "PASS" else "❌"
        print(f"{status_symbol} {test_name}: {result}")
    
    passed = sum(1 for _, result in results if result == "PASS")
    total = len(results)
    
    print(f"\nPassed: {passed}/{total}")
    print("=" * 70)
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
