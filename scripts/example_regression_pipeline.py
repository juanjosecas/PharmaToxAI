"""
Minimal regression example for QSAR modeling.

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
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

# Import pharmatoxai modules
# Note: If you get import errors, install the package with: pip install -e .
from pharmatoxai.training import (
    train_regression_model,
    get_regression_model_registry,
    save_experiment,
    cross_validate_model,
)
from pharmatoxai.evaluation import (
    evaluate_regression_with_train,
    calculate_metrics,
)


def main():
    print("=" * 70)
    print("QSAR REGRESSION PIPELINE - MINIMAL EXAMPLE")
    print("=" * 70)
    
    # =========================================================
    # 1. Generate synthetic molecular descriptor data
    # =========================================================
    print("\n[1] Generating synthetic data (mimicking molecular descriptors)...")
    
    # Simulate 500 molecules with 100 descriptors
    X, y = make_regression(
        n_samples=500,
        n_features=100,
        n_informative=20,
        noise=10.0,
        random_state=42
    )
    
    # Convert to DataFrame (mimic real descriptor names)
    feature_names = [f"MorganFP_{i}" for i in range(100)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="Activity")
    
    print(f"  Dataset: {X_df.shape[0]} molecules, {X_df.shape[1]} descriptors")
    print(f"  Target range: [{y_series.min():.2f}, {y_series.max():.2f}]")
    
    # =========================================================
    # 2. Train/test split
    # =========================================================
    print("\n[2] Splitting data (80/20 train/test)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_series, test_size=0.2, random_state=42
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # =========================================================
    # 3. Show available models
    # =========================================================
    print("\n[3] Available regression models:")
    registry = get_regression_model_registry()
    for model_name, config in registry.items():
        print(f"  • {model_name:20s} - {config['notes']}")
    
    # =========================================================
    # 4. Train a model (Random Forest as baseline)
    # =========================================================
    print("\n[4] Training Random Forest model...")
    
    model = train_regression_model(
        X_train,
        y_train,
        model_type="random_forest",
        tune=True,  # Enable hyperparameter tuning
        transformer=None,  # No target transformation for this simple example
        verbose=True,
    )
    
    print("  ✓ Training complete!")
    
    # =========================================================
    # 5. Evaluate on test set with overfitting detection
    # =========================================================
    print("\n[5] Evaluating model on train and test sets...")
    
    eval_results = evaluate_regression_with_train(
        model, X_train, y_train, X_test, y_test
    )
    
    print("\n  Train Metrics:")
    for metric, value in eval_results["train"].items():
        print(f"    {metric:15s}: {value:.4f}")
    
    print("\n  Test Metrics:")
    for metric, value in eval_results["test"].items():
        print(f"    {metric:15s}: {value:.4f}")
    
    print("\n  Overfitting Diagnostics:")
    print(f"    R² Gap (Train - Test): {eval_results['r2_gap']:.4f}")
    print(f"    Overfitting Flag: {eval_results['overfitting_flag']}")
    print(f"    Severity: {eval_results['overfitting_severity']}")
    
    if eval_results['overfitting_flag']:
        print("    ⚠️  Warning: Model may be overfitting. Consider regularization or more data.")
    else:
        print("    ✓ Model generalizes well to test set")
    
    # =========================================================
    # 6. Cross-validation for robust assessment
    # =========================================================
    print("\n[6] Running 5-fold cross-validation...")
    
    cv_results = cross_validate_model(
        model, X_train, y_train, cv=5, return_train_score=True
    )
    
    print("\n  CV Summary:")
    print(cv_results["summary"].to_string(index=False))
    
    # =========================================================
    # 7. Save complete experiment for reproducibility
    # =========================================================
    print("\n[7] Saving complete experiment...")
    
    saved_files = save_experiment(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cv_results=cv_results,
        experiment_name="example_regression_rf",
        output_dir="experiments",
        compress=False,
    )
    
    print(f"\n  Experiment saved with {len(saved_files)} files:")
    for key, path in saved_files.items():
        print(f"    • {key}: {path}")
    
    # =========================================================
    # 8. Compare multiple models (optional)
    # =========================================================
    print("\n[8] Comparing multiple models (optional quick comparison)...")
    
    models_to_test = ["random_forest", "extra_trees", "xgboost"]
    comparison_results = {}
    
    for model_name in models_to_test:
        print(f"\n  Training {model_name}...")
        model_comp = train_regression_model(
            X_train, y_train,
            model_type=model_name,
            tune=False,  # Skip tuning for speed
            verbose=False,
        )
        
        # Quick evaluation
        y_pred = model_comp.predict(X_test)
        metrics = calculate_metrics(y_test.values, y_pred)
        comparison_results[model_name] = metrics
        
        print(f"    R²: {metrics['R2']:.4f}, RMSE: {metrics['RMSE']:.4f}")
    
    print("\n" + "=" * 70)
    print("EXAMPLE COMPLETE!")
    print("=" * 70)
    print("\nKey takeaways:")
    print("  • Use train_regression_model() for training")
    print("  • Use evaluate_regression_with_train() for overfitting detection")
    print("  • Use cross_validate_model() for robust CV assessment")
    print("  • Use save_experiment() for full reproducibility")
    print("  • Check overfitting_flag before deploying models")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
