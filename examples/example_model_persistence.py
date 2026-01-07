"""
Example: Model Persistence Usage

This example demonstrates how to use the model persistence module to save and load
trained QSAR models with all necessary artifacts for reproducibility.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Import pharmatoxai functions
import sys
sys.path.insert(0, 'src')

from pharmatoxai.model_persistence import (
    save_model,
    load_model,
    save_pipeline,
    load_pipeline,
    list_saved_models,
    export_model_summary,
)


def example_regression_workflow():
    """Example: Complete regression workflow with model persistence."""
    print("=" * 70)
    print("EXAMPLE: Regression Model Workflow")
    print("=" * 70)
    
    # 1. Create synthetic QSAR data
    print("\n1. Creating synthetic QSAR dataset...")
    np.random.seed(42)
    n_samples = 200
    n_features = 50
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"MorganFP_{i}" for i in range(n_features)]
    )
    y_train = pd.Series(
        5 + 2 * X_train.iloc[:, 0] - 1.5 * X_train.iloc[:, 1] + np.random.randn(n_samples) * 0.5,
        name="pIC50"
    )
    
    X_test = pd.DataFrame(
        np.random.randn(50, n_features),
        columns=[f"MorganFP_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(
        5 + 2 * X_test.iloc[:, 0] - 1.5 * X_test.iloc[:, 1] + np.random.randn(50) * 0.5,
        name="pIC50"
    )
    
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
    
    # 2. Train model
    print("\n2. Training Random Forest model...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Calculate train/test R²
    train_r2 = model.score(X_train, y_train)
    test_r2 = model.score(X_test, y_test)
    print(f"   Train R²: {train_r2:.4f}")
    print(f"   Test R²: {test_r2:.4f}")
    
    # 3. Save the model
    print("\n3. Saving model...")
    saved_files = save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path="models",
        model_name="qsar_pic50_model",
        metadata={
            "endpoint": "pIC50",
            "descriptor_type": "Morgan Fingerprints",
            "notes": "Example QSAR model for IC50 prediction"
        }
    )
    
    # 4. List all saved models
    print("\n4. Listing all saved models...")
    models_df = list_saved_models("models")
    print(models_df[["model_name", "task_type", "n_features", "n_train_samples"]])
    
    # 5. Export model summary
    print("\n5. Exporting model summary...")
    export_model_summary("models/qsar_pic50_model")
    
    print("\n✅ Regression workflow completed!")


def example_classification_workflow():
    """Example: Complete classification workflow with model persistence."""
    print("\n" + "=" * 70)
    print("EXAMPLE: Classification Model Workflow")
    print("=" * 70)
    
    # 1. Create synthetic classification data
    print("\n1. Creating synthetic classification dataset...")
    np.random.seed(42)
    n_samples = 200
    n_features = 50
    
    X_train = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"MorganFP_{i}" for i in range(n_features)]
    )
    # Create binary classification (toxic vs non-toxic)
    y_train = pd.Series(
        (X_train.iloc[:, 0] + X_train.iloc[:, 1] > 0).astype(int),
        name="toxicity"
    )
    
    X_test = pd.DataFrame(
        np.random.randn(50, n_features),
        columns=[f"MorganFP_{i}" for i in range(n_features)]
    )
    y_test = pd.Series(
        (X_test.iloc[:, 0] + X_test.iloc[:, 1] > 0).astype(int),
        name="toxicity"
    )
    
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"   Class distribution: {y_train.value_counts().to_dict()}")
    
    # 2. Train model
    print("\n2. Training Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Calculate train/test accuracy
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"   Train Accuracy: {train_acc:.4f}")
    print(f"   Test Accuracy: {test_acc:.4f}")
    
    # 3. Save the model
    print("\n3. Saving model...")
    saved_files = save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path="models",
        model_name="toxicity_classifier",
        metadata={
            "endpoint": "Binary toxicity",
            "descriptor_type": "Morgan Fingerprints",
            "notes": "Example classification model for toxicity prediction"
        }
    )
    
    print("\n✅ Classification workflow completed!")


def example_load_and_predict():
    """Example: Load a saved model and make predictions."""
    print("\n" + "=" * 70)
    print("EXAMPLE: Load Model and Predict")
    print("=" * 70)
    
    # 1. Load the regression model
    print("\n1. Loading saved regression model...")
    loaded = load_model(
        "models/qsar_pic50_model",
        load_data=True,
        verbose=True
    )
    
    # 2. Make predictions on test set
    print("\n2. Making predictions...")
    model = loaded["model"]
    X_test = loaded["X_test"]
    y_test = loaded["y_test"]
    
    predictions = model.predict(X_test)
    
    # Calculate metrics
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    
    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    
    print(f"   R²: {r2:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE: {mae:.4f}")
    
    # 3. Load classification model
    print("\n3. Loading saved classification model...")
    loaded_clf = load_model(
        "models/toxicity_classifier",
        load_data=True,
        verbose=False
    )
    
    # 4. Make predictions
    print("\n4. Making classification predictions...")
    clf_predictions = loaded_clf["model"].predict(loaded_clf["X_test"])
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score
    
    accuracy = accuracy_score(loaded_clf["y_test"], clf_predictions)
    precision = precision_score(loaded_clf["y_test"], clf_predictions)
    recall = recall_score(loaded_clf["y_test"], clf_predictions)
    
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    
    print("\n✅ Prediction workflow completed!")


def example_pipeline_workflow():
    """Example: Save and load a complete preprocessing + modeling pipeline."""
    print("\n" + "=" * 70)
    print("EXAMPLE: Pipeline Workflow")
    print("=" * 70)
    
    # 1. Create synthetic data
    print("\n1. Creating synthetic dataset...")
    np.random.seed(42)
    X_train = np.random.randn(200, 50)
    y_train = np.random.randn(200)
    X_test = np.random.randn(50, 50)
    
    # 2. Create and fit pipeline
    print("\n2. Creating and fitting pipeline...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestRegressor(n_estimators=50, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    
    print("   Pipeline steps:")
    for name, step in pipeline.steps:
        print(f"     - {name}: {type(step).__name__}")
    
    # 3. Save pipeline
    print("\n3. Saving pipeline...")
    pipeline_path = save_pipeline(
        pipeline=pipeline,
        output_path="pipelines",
        pipeline_name="complete_qsar_pipeline",
        metadata={"description": "StandardScaler + RandomForest pipeline"}
    )
    
    # 4. Load pipeline
    print("\n4. Loading pipeline...")
    loaded_pipeline = load_pipeline(pipeline_path)
    
    # 5. Make predictions
    print("\n5. Making predictions with loaded pipeline...")
    predictions = loaded_pipeline.predict(X_test)
    print(f"   Generated {len(predictions)} predictions")
    
    print("\n✅ Pipeline workflow completed!")


def run_all_examples():
    """Run all example workflows."""
    print("\n" + "=" * 70)
    print("MODEL PERSISTENCE EXAMPLES")
    print("=" * 70)
    
    try:
        example_regression_workflow()
        example_classification_workflow()
        example_load_and_predict()
        example_pipeline_workflow()
        
        print("\n" + "=" * 70)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_examples()
