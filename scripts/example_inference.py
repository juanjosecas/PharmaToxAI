"""
Example: Model Inference Usage

This example demonstrates how to use the inference module to make predictions
with saved QSAR/QSPR models for both regression and classification tasks.
"""

import pandas as pd
import numpy as np
import sys
sys.path.insert(0, 'src')

from pharmatoxai.model_persistence import save_model
from pharmatoxai.inference import (
    predict,
    batch_predict,
    load_and_predict,
    predict_with_uncertainty,
    get_model_info,
    validate_features,
)
from pharmatoxai.training import train_regression_model, train_classification_model


def example_1_basic_regression_inference():
    """Example 1: Basic regression model inference."""
    print("=" * 70)
    print("EXAMPLE 1: Basic Regression Inference")
    print("=" * 70)
    
    # 1. Create and train a model (in practice, this would be done separately)
    print("\n1. Creating synthetic training data and training model...")
    np.random.seed(42)
    X_train = pd.DataFrame(
        np.random.randn(200, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    y_train = pd.Series(
        3 * X_train["MorganFP_0"] - 2 * X_train["MorganFP_1"] + np.random.randn(200) * 0.5,
        name="pIC50"
    )
    
    X_test = pd.DataFrame(
        np.random.randn(50, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    y_test = pd.Series(
        3 * X_test["MorganFP_0"] - 2 * X_test["MorganFP_1"] + np.random.randn(50) * 0.5,
        name="pIC50"
    )
    
    model = train_regression_model(X_train, y_train, model_type="random_forest", tune=False, verbose=False)
    
    # 2. Save the model
    print("\n2. Saving model...")
    save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path="models",
        model_name="example_pic50_model",
    )
    
    # 3. Create new molecules for prediction
    print("\n3. Creating new molecules for prediction...")
    X_new = pd.DataFrame(
        np.random.randn(10, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    print(f"   New molecules: {len(X_new)}")
    
    # 4. Make predictions
    print("\n4. Making predictions...")
    predictions = predict(
        model_path="models/example_pic50_model",
        X_new=X_new,
        verbose=True,
    )
    
    print(f"\n   Predictions:")
    for i, pred in enumerate(predictions[:5], 1):
        print(f"     Molecule {i}: pIC50 = {pred:.2f}")
    
    print("\n✅ Example 1 completed!")


def example_2_classification_with_probabilities():
    """Example 2: Classification with probability predictions."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Classification with Probabilities")
    print("=" * 70)
    
    # 1. Create and train a classification model
    print("\n1. Creating classification data and training model...")
    np.random.seed(42)
    X_train = pd.DataFrame(
        np.random.randn(200, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    y_train = pd.Series(
        (X_train["MorganFP_0"] + X_train["MorganFP_1"] > 0).astype(int),
        name="toxicity"
    )
    
    X_test = pd.DataFrame(
        np.random.randn(50, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    y_test = pd.Series(
        (X_test["MorganFP_0"] + X_test["MorganFP_1"] > 0).astype(int),
        name="toxicity"
    )
    
    model = train_classification_model(
        X_train, y_train, model_type="random_forest", tune=False
    )
    
    # 2. Save the model
    print("\n2. Saving classification model...")
    save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path="models",
        model_name="example_toxicity_classifier",
    )
    
    # 3. Create new molecules
    print("\n3. Creating new molecules for classification...")
    X_new = pd.DataFrame(
        np.random.randn(10, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    
    # 4. Make predictions with probabilities
    print("\n4. Making predictions with probabilities...")
    predictions, probabilities = predict(
        model_path="models/example_toxicity_classifier",
        X_new=X_new,
        return_proba=True,
        verbose=True,
    )
    
    print(f"\n   Predictions with confidence:")
    for i in range(min(5, len(predictions))):
        pred_class = "Toxic" if predictions[i] == 1 else "Non-toxic"
        confidence = probabilities[i, predictions[i]] * 100
        print(f"     Molecule {i+1}: {pred_class} (confidence: {confidence:.1f}%)")
    
    print("\n✅ Example 2 completed!")


def example_3_batch_prediction():
    """Example 3: Batch prediction for large datasets."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Batch Prediction")
    print("=" * 70)
    
    # Assume we have the model from Example 1
    print("\n1. Creating multiple batches of molecules...")
    
    # Simulate processing molecules from different sources
    batch_1 = pd.DataFrame(
        np.random.randn(20, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    batch_2 = pd.DataFrame(
        np.random.randn(15, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    batch_3 = pd.DataFrame(
        np.random.randn(25, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    
    batches = [batch_1, batch_2, batch_3]
    print(f"   Created {len(batches)} batches:")
    for i, batch in enumerate(batches, 1):
        print(f"     Batch {i}: {len(batch)} molecules")
    
    # 2. Process all batches at once
    print("\n2. Processing all batches...")
    all_predictions = batch_predict(
        model_path="models/example_pic50_model",
        X_list=batches,
        aggregate="concat",
        verbose=True,
    )
    
    print(f"\n   Total predictions: {len(all_predictions)}")
    print(f"   Mean prediction: {np.mean(all_predictions):.2f}")
    print(f"   Std prediction: {np.std(all_predictions):.2f}")
    
    # 3. Keep predictions separate per batch
    print("\n3. Processing with separate results per batch...")
    separate_predictions = batch_predict(
        model_path="models/example_pic50_model",
        X_list=batches,
        aggregate="separate",
        verbose=False,
    )
    
    for i, preds in enumerate(separate_predictions, 1):
        print(f"   Batch {i}: mean={np.mean(preds):.2f}, std={np.std(preds):.2f}")
    
    print("\n✅ Example 3 completed!")


def example_4_uncertainty_estimation():
    """Example 4: Prediction with uncertainty for ensemble models."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Uncertainty Estimation")
    print("=" * 70)
    
    # Using the regression model from Example 1
    print("\n1. Creating test molecules...")
    X_new = pd.DataFrame(
        np.random.randn(10, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    
    # 2. Make predictions with uncertainty estimates
    print("\n2. Making predictions with uncertainty...")
    result = predict_with_uncertainty(
        model_path="models/example_pic50_model",
        X_new=X_new,
        verbose=True,
    )
    
    # 3. Display results
    print(f"\n   Predictions with 95% confidence intervals:")
    for i in range(len(result["predictions"])):
        pred = result["predictions"][i]
        lower = result["lower_bound"][i]
        upper = result["upper_bound"][i]
        std = result["std"][i]
        print(f"     Molecule {i+1}: {pred:.2f} ± {std:.2f} [{lower:.2f}, {upper:.2f}]")
    
    print("\n✅ Example 4 completed!")


def example_5_load_and_evaluate():
    """Example 5: Load model and evaluate on new data with metrics."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Load and Evaluate")
    print("=" * 70)
    
    # 1. Create a test dataset with known labels
    print("\n1. Creating test dataset with labels...")
    X_test = pd.DataFrame(
        np.random.randn(30, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    y_test = pd.Series(
        3 * X_test["MorganFP_0"] - 2 * X_test["MorganFP_1"] + np.random.randn(30) * 0.5,
        name="pIC50"
    )
    
    # Combine into a single DataFrame
    test_data = X_test.copy()
    test_data["pIC50"] = y_test
    
    # Save to CSV
    test_data.to_csv("/tmp/test_molecules.csv", index=False)
    print(f"   Saved test data: {len(test_data)} molecules")
    
    # 2. Load model and predict with metrics
    print("\n2. Loading model and making predictions with evaluation...")
    result = load_and_predict(
        model_path="models/example_pic50_model",
        data_path="/tmp/test_molecules.csv",
        target_col="pIC50",
        return_metrics=True,
        verbose=True,
    )
    
    # 3. Display metrics
    print(f"\n   Model Performance:")
    for metric, value in result["metrics"].items():
        print(f"     {metric.upper()}: {value:.4f}")
    
    # Clean up
    import os
    os.remove("/tmp/test_molecules.csv")
    
    print("\n✅ Example 5 completed!")


def example_6_feature_validation():
    """Example 6: Validate features before prediction."""
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Feature Validation")
    print("=" * 70)
    
    # 1. Get model information
    print("\n1. Getting model information...")
    info = get_model_info("models/example_pic50_model", verbose=True)
    
    # 2. Create correctly formatted data
    print("\n2. Creating correctly formatted data...")
    X_correct = pd.DataFrame(
        np.random.randn(5, 20),
        columns=[f"MorganFP_{i}" for i in range(20)]
    )
    
    validation = validate_features(
        model_path="models/example_pic50_model",
        X_new=X_correct,
        raise_error=False,
    )
    
    print(f"\n   Validation result: {validation['message']}")
    
    # 3. Create incorrectly formatted data (missing features)
    print("\n3. Testing with incorrect data (missing features)...")
    X_wrong = pd.DataFrame(
        np.random.randn(5, 10),
        columns=[f"MorganFP_{i}" for i in range(10)]  # Only half the features
    )
    
    validation_wrong = validate_features(
        model_path="models/example_pic50_model",
        X_new=X_wrong,
        raise_error=False,
    )
    
    print(f"\n   Validation result: {validation_wrong['message']}")
    if not validation_wrong['valid']:
        print(f"   Missing features: {validation_wrong['missing_features'][:5]}...")
    
    print("\n✅ Example 6 completed!")


def run_all_examples():
    """Run all inference examples."""
    print("\n" + "=" * 70)
    print("MODEL INFERENCE EXAMPLES")
    print("=" * 70)
    
    try:
        example_1_basic_regression_inference()
        example_2_classification_with_probabilities()
        example_3_batch_prediction()
        example_4_uncertainty_estimation()
        example_5_load_and_evaluate()
        example_6_feature_validation()
        
        print("\n" + "=" * 70)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print("\nSaved models are in the 'models' directory")
        print("You can now use these models for inference on new data")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_examples()
