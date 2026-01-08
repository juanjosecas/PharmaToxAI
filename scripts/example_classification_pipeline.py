"""
Minimal classification example for QSAR modeling.

Shows end-to-end workflow: data loading → training → evaluation → persistence.
Uses synthetic data for demo purposes.

Installation:
    Run from the repository root:
    pip install -e .
    
    Or add src to PYTHONPATH:
    export PYTHONPATH="${PYTHONPATH}:/path/to/PharmaToxAI/src"
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Import pharmatoxai modules
# Note: If you get import errors, install the package with: pip install -e .
from pharmatoxai.training import (
    train_classification_model,
    get_classification_model_registry,
    save_classification_experiment,
    cross_validate_classification,
)
from pharmatoxai.evaluation import (
    evaluate_classification_with_train,
    check_class_imbalance,
    calculate_classification_metrics,
)


def main():
    print("=" * 70)
    print("QSAR CLASSIFICATION PIPELINE - MINIMAL EXAMPLE")
    print("=" * 70)
    
    # =========================================================
    # 1. Generate synthetic molecular descriptor data
    # =========================================================
    print("\n[1] Generating synthetic data (mimicking molecular descriptors)...")
    
    # Simulate 400 molecules with 100 descriptors for binary classification
    X, y = make_classification(
        n_samples=400,
        n_features=100,
        n_informative=20,
        n_redundant=10,
        n_classes=2,
        weights=[0.7, 0.3],  # Imbalanced classes to demonstrate warning
        random_state=42,
        flip_y=0.05  # Add some label noise
    )
    
    # Convert to DataFrame (mimic real descriptor names)
    feature_names = [f"MorganFP_{i}" for i in range(100)]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    # Use string labels to demonstrate encoding
    y_series = pd.Series(["Active" if label == 1 else "Inactive" for label in y], name="Activity")
    
    print(f"  Dataset: {X_df.shape[0]} molecules, {X_df.shape[1]} descriptors")
    print(f"  Class distribution:")
    print(y_series.value_counts())
    
    # =========================================================
    # 2. Train/test split
    # =========================================================
    print("\n[2] Splitting data (80/20 train/test)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_series, test_size=0.2, random_state=42, stratify=y_series
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # =========================================================
    # 3. Check for class imbalance
    # =========================================================
    print("\n[3] Checking for class imbalance...")
    
    # Convert to encoded form for imbalance check
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    
    imbalance_check = check_class_imbalance(y_train_encoded)
    
    print(f"  Imbalanced: {imbalance_check['is_imbalanced']}")
    print(f"  Imbalance ratio: {imbalance_check['imbalance_ratio']:.3f}")
    print(f"  Class distribution:")
    for cls, stats in imbalance_check['class_distribution'].items():
        print(f"    Class {cls}: {stats['count']} ({stats['percentage']:.1f}%)")
    
    if imbalance_check['warning']:
        print(f"\n  ⚠️  {imbalance_check['warning']}")
    
    # =========================================================
    # 4. Show available models
    # =========================================================
    print("\n[4] Available classification models:")
    registry = get_classification_model_registry()
    for model_name, config in registry.items():
        print(f"  • {model_name:20s} - {config['notes']}")
    
    # =========================================================
    # 5. Train a model (Random Forest as baseline)
    # =========================================================
    print("\n[5] Training Random Forest classifier...")
    
    model = train_classification_model(
        X_train,
        y_train,
        model_type="random_forest",
        tune=True,  # Enable hyperparameter tuning
        random_state=42,
    )
    
    print("  ✓ Training complete!")
    print(f"  Model handles string labels automatically: {model.classes_}")
    
    # =========================================================
    # 6. Evaluate on test set with overfitting detection
    # =========================================================
    print("\n[6] Evaluating model on train and test sets...")
    
    eval_results = evaluate_classification_with_train(
        model, X_train, y_train, X_test, y_test
    )
    
    print("\n  Train Metrics:")
    for metric, value in eval_results["train"].items():
        if isinstance(value, (int, float)):
            print(f"    {metric:20s}: {value:.4f}")
    
    print("\n  Test Metrics:")
    for metric, value in eval_results["test"].items():
        if isinstance(value, (int, float)):
            print(f"    {metric:20s}: {value:.4f}")
    
    print("\n  Overfitting Diagnostics:")
    print(f"    Accuracy Gap: {eval_results['accuracy_gap']:.4f}")
    print(f"    Overfitting Flag: {eval_results['overfitting_flag']}")
    print(f"    Severity: {eval_results['overfitting_severity']}")
    
    if eval_results['overfitting_flag']:
        print("    ⚠️  Warning: Model may be overfitting.")
    else:
        print("    ✓ Model generalizes well to test set")
    
    # =========================================================
    # 7. Cross-validation for robust assessment
    # =========================================================
    print("\n[7] Running 5-fold cross-validation...")
    
    # Create a base model for CV (CV needs unfitted estimator)
    from sklearn.ensemble import RandomForestClassifier
    base_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    cv_results = cross_validate_classification(
        base_model, X_train, y_train, cv=5, return_train_score=True
    )
    
    print("\n  CV Summary:")
    print(cv_results["summary"].to_string(index=False))
    
    # =========================================================
    # 8. Confusion matrix and predictions
    # =========================================================
    print("\n[8] Analyzing predictions...")
    
    from sklearn.metrics import confusion_matrix
    
    # Make predictions (automatically in original label space)
    y_pred = model.predict(X_test)
    
    # Get confusion matrix
    from pharmatoxai.evaluation import get_confusion_matrix
    cm = get_confusion_matrix(
        model.transform_labels(y_test),
        model.transform_labels(y_pred),
        labels=["Inactive", "Active"]
    )
    
    print("\n  Confusion Matrix:")
    print(cm)
    
    # =========================================================
    # 9. Save complete experiment for reproducibility
    # =========================================================
    print("\n[9] Saving complete experiment...")
    
    saved_files = save_classification_experiment(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cv_results=cv_results,
        experiment_name="example_classification_rf",
        output_dir="experiments",
        compress=False,
    )
    
    print(f"\n  Experiment saved with {len(saved_files)} files:")
    for key, path in saved_files.items():
        print(f"    • {key}: {path}")
    
    # =========================================================
    # 10. Compare multiple models (optional)
    # =========================================================
    print("\n[10] Comparing multiple models (optional quick comparison)...")
    
    models_to_test = ["random_forest", "extra_trees", "xgboost", "logistic"]
    comparison_results = {}
    
    for model_name in models_to_test:
        print(f"\n  Training {model_name}...")
        model_comp = train_classification_model(
            X_train, y_train,
            model_type=model_name,
            tune=False,  # Skip tuning for speed
        )
        
        # Quick evaluation
        y_pred_comp = model_comp.predict(X_test)
        y_pred_encoded = model_comp.predict_encoded(X_test)
        y_test_encoded = model_comp.transform_labels(y_test)
        
        metrics = calculate_classification_metrics(
            y_test_encoded, y_pred_encoded, average="binary"
        )
        comparison_results[model_name] = metrics
        
        print(f"    Accuracy: {metrics['Accuracy']:.4f}, F1: {metrics['F1']:.4f}, ROC-AUC: {metrics.get('ROC_AUC', 'N/A')}")
    
    print("\n" + "=" * 70)
    print("EXAMPLE COMPLETE!")
    print("=" * 70)
    print("\nKey takeaways:")
    print("  • Use train_classification_model() for training")
    print("  • Model handles string labels automatically (encoding/decoding)")
    print("  • Use check_class_imbalance() to detect imbalanced datasets")
    print("  • Use evaluate_classification_with_train() for overfitting detection")
    print("  • Use cross_validate_classification() for robust CV assessment")
    print("  • Use save_classification_experiment() for full reproducibility")
    print("  • Check overfitting_flag and class_imbalance warnings before deployment")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
