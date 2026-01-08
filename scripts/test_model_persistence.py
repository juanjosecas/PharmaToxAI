"""
Simple test for model persistence functionality.
"""

import os
import shutil
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Import the new module functions
from src.pharmatoxai.model_persistence import (
    save_model,
    load_model,
    save_pipeline,
    load_pipeline,
    list_saved_models,
    export_model_summary,
)


def test_regression_model_save_load():
    """Test saving and loading a regression model."""
    print("\n" + "=" * 70)
    print("TEST: Regression Model Save/Load")
    print("=" * 70)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 100
    n_features = 10
    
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
    
    # Train a simple model
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    
    # Save the model
    output_dir = "/tmp/test_models"
    saved_files = save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path=output_dir,
        model_name="test_regression_model",
        task_type="regression",
    )
    
    print(f"\n✅ Model saved successfully")
    print(f"   Files saved: {len(saved_files)}")
    
    # Load the model
    loaded = load_model(
        os.path.join(output_dir, "test_regression_model"),
        load_data=True,
    )
    
    print(f"\n✅ Model loaded successfully")
    print(f"   Components loaded: {list(loaded.keys())}")
    
    # Test prediction
    predictions = loaded["model"].predict(loaded["X_test"])
    print(f"\n✅ Predictions generated: {len(predictions)} samples")
    
    # Clean up
    shutil.rmtree(output_dir)
    print(f"\n✅ Test directory cleaned up")
    
    return True


def test_classification_model_save_load():
    """Test saving and loading a classification model."""
    print("\n" + "=" * 70)
    print("TEST: Classification Model Save/Load")
    print("=" * 70)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 100
    n_features = 10
    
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
    
    # Train a simple model
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    
    # Save the model
    output_dir = "/tmp/test_models"
    saved_files = save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path=output_dir,
        model_name="test_classification_model",
        task_type="classification",
    )
    
    print(f"\n✅ Model saved successfully")
    print(f"   Files saved: {len(saved_files)}")
    
    # Load the model
    loaded = load_model(
        os.path.join(output_dir, "test_classification_model"),
        load_data=True,
    )
    
    print(f"\n✅ Model loaded successfully")
    print(f"   Components loaded: {list(loaded.keys())}")
    
    # Test prediction
    predictions = loaded["model"].predict(loaded["X_test"])
    print(f"\n✅ Predictions generated: {len(predictions)} samples")
    
    # Clean up
    shutil.rmtree(output_dir)
    print(f"\n✅ Test directory cleaned up")
    
    return True


def test_pipeline_save_load():
    """Test saving and loading a pipeline."""
    print("\n" + "=" * 70)
    print("TEST: Pipeline Save/Load")
    print("=" * 70)
    
    # Create synthetic data
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randn(100)
    
    # Create and fit a pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestRegressor(n_estimators=10, random_state=42))
    ])
    pipeline.fit(X, y)
    
    # Save the pipeline
    output_dir = "/tmp/test_pipelines"
    os.makedirs(output_dir, exist_ok=True)
    
    pipeline_path = save_pipeline(
        pipeline=pipeline,
        output_path=output_dir,
        pipeline_name="test_pipeline",
    )
    
    print(f"\n✅ Pipeline saved successfully")
    
    # Load the pipeline
    loaded_pipeline = load_pipeline(pipeline_path)
    
    print(f"\n✅ Pipeline loaded successfully")
    
    # Test prediction
    predictions = loaded_pipeline.predict(X[:10])
    print(f"\n✅ Predictions generated: {len(predictions)} samples")
    
    # Clean up
    shutil.rmtree(output_dir)
    print(f"\n✅ Test directory cleaned up")
    
    return True


def test_list_models():
    """Test listing saved models."""
    print("\n" + "=" * 70)
    print("TEST: List Saved Models")
    print("=" * 70)
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 50
    n_features = 5
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train = pd.Series(np.random.randn(n_samples), name="target")
    X_test = pd.DataFrame(
        np.random.randn(25, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(np.random.randn(25), name="target")
    
    # Save multiple models
    output_dir = "/tmp/test_models"
    
    for i in range(3):
        model = RandomForestRegressor(n_estimators=5, random_state=42 + i)
        model.fit(X_train, y_train)
        
        save_model(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            output_path=output_dir,
            model_name=f"test_model_{i}",
            task_type="regression",
        )
    
    # List models
    models_df = list_saved_models(output_dir)
    
    print(f"\n✅ Found {len(models_df)} saved models")
    print("\nModels DataFrame:")
    print(models_df[["model_name", "task_type", "model_type", "n_features"]])
    
    # Clean up
    shutil.rmtree(output_dir)
    print(f"\n✅ Test directory cleaned up")
    
    return True


def test_export_summary():
    """Test exporting model summary."""
    print("\n" + "=" * 70)
    print("TEST: Export Model Summary")
    print("=" * 70)
    
    # Create and save a model
    np.random.seed(42)
    n_samples = 50
    n_features = 5
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train = pd.Series(np.random.randn(n_samples), name="target")
    X_test = pd.DataFrame(
        np.random.randn(25, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(np.random.randn(25), name="target")
    
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    
    output_dir = "/tmp/test_models"
    save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path=output_dir,
        model_name="test_summary_model",
        task_type="regression",
    )
    
    # Export summary
    model_path = os.path.join(output_dir, "test_summary_model")
    summary = export_model_summary(model_path)
    
    print(f"\n✅ Model summary exported successfully")
    
    # Clean up
    shutil.rmtree(output_dir)
    print(f"\n✅ Test directory cleaned up")
    
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("RUNNING MODEL PERSISTENCE TESTS")
    print("=" * 70)
    
    tests = [
        ("Regression Model Save/Load", test_regression_model_save_load),
        ("Classification Model Save/Load", test_classification_model_save_load),
        ("Pipeline Save/Load", test_pipeline_save_load),
        ("List Saved Models", test_list_models),
        ("Export Model Summary", test_export_summary),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, "PASS" if success else "FAIL"))
        except Exception as e:
            print(f"\n❌ Test failed: {test_name}")
            print(f"   Error: {str(e)}")
            results.append((test_name, "FAIL"))
    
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
