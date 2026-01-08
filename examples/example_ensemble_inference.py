"""
Example: Ensemble Inference with Multiple Models

This example demonstrates how to use multiple trained models together
as an ensemble for improved predictions with uncertainty estimation.
"""

import pandas as pd
import numpy as np
import sys
sys.path.insert(0, 'src')

from pharmatoxai.model_persistence import save_model
from pharmatoxai.inference import (
    load_ensemble_models,
    predict_ensemble,
    predict_ensemble_classification,
    evaluate_ensemble,
    load_and_predict_ensemble,
)
from pharmatoxai.training import train_regression_model, train_classification_model


def example_1_regression_ensemble():
    """Example 1: Create and use a regression ensemble."""
    print("=" * 70)
    print("EXAMPLE 1: Regression Ensemble Inference")
    print("=" * 70)
    
    # 1. Create training data
    print("\n1. Creating training data...")
    np.random.seed(42)
    n_samples = 300
    n_features = 20
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    # True function with some noise
    y_train = pd.Series(
        2 * X_train["feature_0"] - X_train["feature_1"] + 0.5 * X_train["feature_2"] + 
        np.random.randn(n_samples) * 0.3,
        name="target"
    )
    
    X_test = pd.DataFrame(
        np.random.randn(100, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(
        2 * X_test["feature_0"] - X_test["feature_1"] + 0.5 * X_test["feature_2"] + 
        np.random.randn(100) * 0.3,
        name="target"
    )
    
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    # 2. Train multiple models with different algorithms
    print("\n2. Training multiple models...")
    model_configs = [
        ("random_forest", "rf_model"),
        ("xgboost", "xgb_model"),
        ("ridge", "ridge_model"),
    ]
    
    model_paths = []
    
    for model_type, model_name in model_configs:
        print(f"\n   Training {model_type}...")
        try:
            model = train_regression_model(
                X_train, y_train, 
                model_type=model_type, 
                tune=False, 
                verbose=False
            )
            
            # Save model
            save_model(
                model=model,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                output_path="models/ensemble",
                model_name=model_name,
            )
            
            model_path = f"models/ensemble/{model_name}"
            model_paths.append(model_path)
            print(f"   ✅ {model_type} saved to {model_path}")
            
        except Exception as e:
            print(f"   ⚠️  Skipping {model_type}: {str(e)}")
    
    if len(model_paths) < 2:
        print("\n⚠️  Need at least 2 models for ensemble. Skipping example.")
        return
    
    # 3. Load models as ensemble
    print(f"\n3. Loading {len(model_paths)} models as ensemble...")
    ensemble = load_ensemble_models(model_paths, verbose=True)
    
    # 4. Make ensemble predictions with uncertainty
    print("\n4. Making ensemble predictions with uncertainty...")
    X_new = pd.DataFrame(
        np.random.randn(10, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    
    result = predict_ensemble(
        ensemble=ensemble,
        X_new=X_new,
        aggregation="mean",
        return_individual=True,
        return_uncertainty=True,
        verbose=True,
    )
    
    # 5. Display predictions with uncertainty
    print("\n5. Predictions with uncertainty (95% CI):")
    print(f"{'Sample':<10} {'Prediction':<12} {'Std':<10} {'95% CI':<25} {'Agreement':<10}")
    print("-" * 75)
    
    for i in range(len(result["predictions"])):
        pred = result["predictions"][i]
        std = result["std"][i]
        lower = result["lower_bound"][i]
        upper = result["upper_bound"][i]
        agreement = result["model_agreement"][i]
        
        print(f"{i+1:<10} {pred:>10.3f}  {std:>8.3f}  "
              f"[{lower:>6.3f}, {upper:>6.3f}]  {agreement:>8.3f}")
    
    # 6. Show individual model predictions for first sample
    print("\n6. Individual model predictions for first sample:")
    for name, preds in result["individual_predictions"].items():
        print(f"   {name}: {preds[0]:.3f}")
    
    # 7. Evaluate ensemble performance
    print("\n7. Evaluating ensemble performance on test set...")
    evaluation = evaluate_ensemble(
        ensemble=ensemble,
        X_test=X_test,
        y_test=y_test,
        verbose=True,
    )
    
    print("\n✅ Example 1 completed!")


def example_2_classification_ensemble():
    """Example 2: Classification ensemble with voting."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Classification Ensemble with Voting")
    print("=" * 70)
    
    # 1. Create classification data
    print("\n1. Creating classification data...")
    np.random.seed(42)
    n_samples = 300
    n_features = 20
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_train = pd.Series(
        (X_train["feature_0"] + X_train["feature_1"] > 0).astype(int),
        name="class"
    )
    
    X_test = pd.DataFrame(
        np.random.randn(100, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(
        (X_test["feature_0"] + X_test["feature_1"] > 0).astype(int),
        name="class"
    )
    
    print(f"   Class distribution: {y_train.value_counts().to_dict()}")
    
    # 2. Train multiple classifiers
    print("\n2. Training multiple classifiers...")
    model_configs = [
        ("random_forest", "rf_clf"),
        ("xgboost", "xgb_clf"),
        ("logistic", "logistic_clf"),
    ]
    
    model_paths = []
    
    for model_type, model_name in model_configs:
        print(f"\n   Training {model_type}...")
        try:
            model = train_classification_model(
                X_train, y_train,
                model_type=model_type,
                tune=False,
            )
            
            save_model(
                model=model,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                output_path="models/ensemble_clf",
                model_name=model_name,
            )
            
            model_path = f"models/ensemble_clf/{model_name}"
            model_paths.append(model_path)
            print(f"   ✅ {model_type} saved")
            
        except Exception as e:
            print(f"   ⚠️  Skipping {model_type}: {str(e)}")
    
    if len(model_paths) < 2:
        print("\n⚠️  Need at least 2 models for ensemble. Skipping example.")
        return
    
    # 3. Load ensemble
    print(f"\n3. Loading {len(model_paths)} classifiers as ensemble...")
    ensemble = load_ensemble_models(model_paths, verbose=True)
    
    # 4. Make predictions with soft voting
    print("\n4. Making predictions with soft voting...")
    X_new = pd.DataFrame(
        np.random.randn(10, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    
    result = predict_ensemble_classification(
        ensemble=ensemble,
        X_new=X_new,
        return_proba=True,
        return_individual=True,
        voting="soft",
        verbose=True,
    )
    
    # 5. Display predictions with probabilities and entropy
    print("\n5. Predictions with confidence:")
    print(f"{'Sample':<10} {'Class':<8} {'Prob_0':<10} {'Prob_1':<10} {'Entropy':<10}")
    print("-" * 60)
    
    for i in range(len(result["predictions"])):
        pred_class = result["predictions"][i]
        prob_0 = result["probabilities"][i, 0]
        prob_1 = result["probabilities"][i, 1]
        entropy = result["prediction_entropy"][i]
        
        print(f"{i+1:<10} {pred_class:<8} {prob_0:>8.3f}  {prob_1:>8.3f}  {entropy:>8.3f}")
    
    # 6. Show individual predictions
    print("\n6. Individual model predictions for first 3 samples:")
    for name, preds in result["individual_predictions"].items():
        print(f"   {name}: {preds[:3]}")
    
    # 7. Evaluate ensemble
    print("\n7. Evaluating classification ensemble...")
    evaluation = evaluate_ensemble(
        ensemble=ensemble,
        X_test=X_test,
        y_test=y_test,
        verbose=True,
    )
    
    print("\n✅ Example 2 completed!")


def example_3_ensemble_convenience_function():
    """Example 3: Using convenience function for ensemble inference."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Ensemble Convenience Function")
    print("=" * 70)
    
    # Assuming models from Example 1 exist
    model_paths = [
        "models/ensemble/rf_model",
        "models/ensemble/xgb_model",
        "models/ensemble/ridge_model",
    ]
    
    # Check if models exist
    import os
    existing_paths = [p for p in model_paths if os.path.exists(p)]
    
    if len(existing_paths) < 2:
        print("\n⚠️  Models from Example 1 not found. Run Example 1 first.")
        return
    
    # 1. Create test data and save to CSV
    print("\n1. Creating test data...")
    np.random.seed(123)
    n_features = 20
    X_test = pd.DataFrame(
        np.random.randn(50, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(
        2 * X_test["feature_0"] - X_test["feature_1"] + 0.5 * X_test["feature_2"] + 
        np.random.randn(50) * 0.3,
        name="target"
    )
    
    # Save test data
    test_data = X_test.copy()
    test_data["target"] = y_test
    test_data.to_csv("/tmp/ensemble_test_data.csv", index=False)
    print(f"   Saved test data: {len(test_data)} samples")
    
    # 2. Use convenience function
    print("\n2. Using load_and_predict_ensemble...")
    result = load_and_predict_ensemble(
        model_paths=existing_paths,
        data_path="/tmp/ensemble_test_data.csv",
        target_col="target",
        aggregation="mean",
        return_uncertainty=True,
        return_metrics=True,
        verbose=True,
    )
    
    # 3. Display results
    print("\n3. Results summary:")
    print(f"   Ensemble: {result['ensemble_info']['n_models']} models")
    print(f"   Models: {', '.join(result['ensemble_info']['model_names'])}")
    print(f"   Predictions: {len(result['predictions'])} samples")
    print(f"   Mean prediction: {np.mean(result['predictions']):.3f}")
    print(f"   Mean uncertainty (std): {np.mean(result['std']):.3f}")
    print(f"   Mean agreement: {np.mean(result['model_agreement']):.3f}")
    
    if "metrics" in result:
        print("\n   Performance metrics:")
        for metric, value in result["metrics"].items():
            print(f"     {metric}: {value:.4f}")
    
    # Clean up
    import os
    os.remove("/tmp/ensemble_test_data.csv")
    
    print("\n✅ Example 3 completed!")


def example_4_ensemble_with_different_aggregations():
    """Example 4: Compare different aggregation methods."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Comparing Aggregation Methods")
    print("=" * 70)
    
    # Use models from Example 1
    model_paths = [
        "models/ensemble/rf_model",
        "models/ensemble/xgb_model",
        "models/ensemble/ridge_model",
    ]
    
    import os
    existing_paths = [p for p in model_paths if os.path.exists(p)]
    
    if len(existing_paths) < 2:
        print("\n⚠️  Models from Example 1 not found. Run Example 1 first.")
        return
    
    # 1. Load ensemble
    print("\n1. Loading ensemble...")
    ensemble = load_ensemble_models(existing_paths, verbose=False)
    
    # 2. Create test data
    print("\n2. Creating test data...")
    np.random.seed(999)
    n_features = 20
    X_test = pd.DataFrame(
        np.random.randn(100, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(
        2 * X_test["feature_0"] - X_test["feature_1"] + 0.5 * X_test["feature_2"] + 
        np.random.randn(100) * 0.3,
        name="target"
    )
    
    # 3. Compare different aggregation methods
    print("\n3. Comparing aggregation methods...")
    aggregation_methods = ["mean", "median", "weighted_mean"]
    
    from sklearn.metrics import r2_score, mean_squared_error
    
    print(f"\n{'Method':<20} {'R²':<10} {'RMSE':<10} {'Mean Std':<12}")
    print("-" * 55)
    
    for method in aggregation_methods:
        try:
            result = predict_ensemble(
                ensemble=ensemble,
                X_new=X_test,
                aggregation=method,
                return_uncertainty=True,
                verbose=False,
            )
            
            r2 = r2_score(y_test, result["predictions"])
            rmse = np.sqrt(mean_squared_error(y_test, result["predictions"]))
            mean_std = np.mean(result["std"])
            
            print(f"{method:<20} {r2:>8.4f}  {rmse:>8.4f}  {mean_std:>10.4f}")
            
        except Exception as e:
            print(f"{method:<20} Error: {str(e)}")
    
    print("\n✅ Example 4 completed!")


def run_all_examples():
    """Run all ensemble inference examples."""
    print("\n" + "=" * 70)
    print("ENSEMBLE INFERENCE EXAMPLES")
    print("=" * 70)
    
    try:
        example_1_regression_ensemble()
        example_2_classification_ensemble()
        example_3_ensemble_convenience_function()
        example_4_ensemble_with_different_aggregations()
        
        print("\n" + "=" * 70)
        print("ALL ENSEMBLE EXAMPLES COMPLETED!")
        print("=" * 70)
        print("\nKey takeaways:")
        print("1. Ensembles combine multiple models for better predictions")
        print("2. Uncertainty estimates help identify confident vs uncertain predictions")
        print("3. Different aggregation methods can be compared")
        print("4. Ensembles often outperform individual models")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_examples()
