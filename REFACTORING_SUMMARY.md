# QSAR/QSPR Pipeline Refactoring - Implementation Summary

## Overview

This refactoring unifies and robustifies the training, evaluation, and persistence pipeline for QSAR/QSPR modeling in PharmaToxAI. The changes maintain full backward compatibility while adding comprehensive model support and evaluation capabilities.

## Key Changes

### 1. Model Registries

**New Functions:**
- `get_regression_model_registry()` - Returns registry of all supported regression models
- `get_classification_model_registry()` - Returns registry of all supported classification models

**Supported Models:**

#### Regression
- `random_forest` - RandomForestRegressor (fast baseline, handles non-linearities)
- `extra_trees` - ExtraTreesRegressor (similar to RF but faster)
- `gradient_boosting` - GradientBoostingRegressor (sequential, often best performance)
- `xgboost` - XGBRegressor (fast parallelized gradient boosting)
- `lightgbm` - LGBMRegressor (very fast, memory efficient)
- `elasticnet` - ElasticNet (linear model with L1+L2 regularization)
- `svr` - SVR (Support Vector Regression, slow on large datasets)
- `lasso` - Lasso (kept for backward compatibility)
- `ridge` - Ridge (kept for backward compatibility)

#### Classification
- `random_forest` - RandomForestClassifier (fast baseline)
- `extra_trees` - ExtraTreesClassifier (faster than RF)
- `gradient_boosting` - GradientBoostingClassifier (sequential boosting)
- `xgboost` - XGBClassifier (fast parallelized)
- `lightgbm` - LGBMClassifier (very fast)
- `logistic` - LogisticRegression (interpretable baseline)
- `svc` - SVC (Support Vector Classifier, slow on large datasets)

All models include:
- `random_state=42` by default
- Parallelization (`n_jobs=-1`) where available
- Sensible default hyperparameters
- Pre-configured param grids for tuning

### 2. Enhanced Evaluation

**New Functions:**

#### Regression
- `evaluate_regression_with_train()` - Evaluates on both train and test sets
  - Computes R², RMSE, MAE, Pearson R, Spearman R, CCC
  - Calculates R² gap (train - test)
  - Flags overfitting (gap > 0.15)
  - Provides severity levels (low/moderate/high)

#### Classification
- `check_class_imbalance()` - Detects imbalanced datasets
  - Calculates imbalance ratio
  - Provides class distribution statistics
  - Warns when minority class < 20%
  - Suggests remediation (class_weight, SMOTE)

- `evaluate_classification_with_train()` - Evaluates on both train and test sets
  - Computes Accuracy, Precision, Recall, F1, ROC-AUC
  - Calculates accuracy gap (train - test)
  - Flags overfitting (gap > 0.15)
  - Includes class imbalance check

**Existing Functions Enhanced:**
- All evaluation functions maintain backward compatibility
- `evaluate_model()` - Still works as before for simple test-only evaluation

### 3. Model Persistence Enhancements

**Enhanced Metadata:**
- `sklearn_version` - For reproducibility checks
- `numpy_version` - Version tracking
- `pandas_version` - Version tracking
- `random_state` - Seed used (default 42)
- `model_params` - Complete model configuration
- `best_params` - If GridSearchCV was used

**Functions:**
- `save_experiment()` - Saves complete regression experiment
- `load_experiment()` - Loads experiment with all artifacts
- `save_classification_experiment()` - Saves complete classification experiment
- `load_classification_experiment()` - Loads classification experiment

Both save:
- Model (joblib format)
- Complete datasets (X_train, X_test, y_train, y_test as CSV)
- Scaler (if used)
- Cross-validation results
- Applicability Domain flags and thresholds (if computed)
- Rich metadata with versions and parameters

### 4. Examples

Two minimal working examples demonstrate the complete pipeline:

#### `example_regression_pipeline.py`
1. Generate synthetic molecular descriptor data
2. Train/test split
3. Show available models
4. Train Random Forest with hyperparameter tuning
5. Evaluate with overfitting detection
6. Run 5-fold cross-validation
7. Save complete experiment
8. Compare multiple models (RF, ExtraTrees, XGBoost)

#### `example_classification_pipeline.py`
1. Generate synthetic molecular descriptor data with imbalance
2. Train/test split (stratified)
3. Check for class imbalance
4. Show available models
5. Train Random Forest with automatic label encoding
6. Evaluate with overfitting detection
7. Run 5-fold cross-validation
8. Analyze confusion matrix
9. Save complete experiment
10. Compare multiple models

## Usage

### Quick Start - Regression

```python
from pharmatoxai.training import train_regression_model, get_regression_model_registry
from pharmatoxai.evaluation import evaluate_regression_with_train

# Show available models
print(list(get_regression_model_registry().keys()))

# Train model
model = train_regression_model(
    X_train, y_train,
    model_type="xgboost",
    tune=True,
    random_state=42
)

# Evaluate with overfitting detection
results = evaluate_regression_with_train(
    model, X_train, y_train, X_test, y_test
)

print(f"Test R²: {results['test']['R2']:.4f}")
print(f"Overfitting: {results['overfitting_flag']}")
```

### Quick Start - Classification

```python
from pharmatoxai.training import train_classification_model
from pharmatoxai.evaluation import evaluate_classification_with_train, check_class_imbalance

# Check for imbalance
imbalance = check_class_imbalance(y_train)
if imbalance['is_imbalanced']:
    print(imbalance['warning'])

# Train model (handles string labels automatically)
model = train_classification_model(
    X_train, y_train,
    model_type="random_forest",
    tune=True
)

# Evaluate with overfitting detection
results = evaluate_classification_with_train(
    model, X_train, y_train, X_test, y_test
)

print(f"Test Accuracy: {results['test']['Accuracy']:.4f}")
print(f"Overfitting: {results['overfitting_flag']}")
print(f"Imbalanced: {results['class_imbalance']['is_imbalanced']}")
```

## Backward Compatibility

**All existing code continues to work:**
- `train_regression_model()` - Same signature, enhanced internally
- `train_classification_model()` - Same signature, enhanced internally
- `evaluate_model()` - Unchanged for simple evaluations
- `cross_validate_model()` - Unchanged
- Existing notebooks require no modifications

## TODO Items (Future Enhancements)

### Models
- [ ] Add CatBoost when dealing with categorical features
- [ ] Add HistGradientBoosting for very large datasets (>50k samples)
- [ ] Consider stacking/voting ensembles for production models
- [ ] Add neural network models (MLPRegressor/Classifier) for complex non-linear relationships
- [ ] Support multi-output regression (predicting multiple endpoints)

### Hyperparameter Optimization
- [ ] Integrate Optuna for automated hyperparameter optimization
- [ ] Add Bayesian optimization support

### Evaluation
- [ ] Add statistical tests for overfitting (paired t-test on CV folds)
- [ ] Add learning curves for visualizing training dynamics
- [ ] Include prediction uncertainty estimates (conformal prediction)
- [ ] Add leverage-based AD checks (Williams plot diagnostics)
- [ ] Implement SHAP-based feature space coverage analysis

### Persistence
- [ ] Add ONNX export for deployment in production environments
- [ ] Add automatic report generation (PDF/HTML) with metrics and plots
- [ ] Store feature importance rankings for interpretability

### Imbalanced Data
- [ ] Automatic SMOTE/ADASYN suggestions based on imbalance severity
- [ ] Compute cost-sensitive learning weights
- [ ] Add stratification recommendations for cross-validation

## Testing

Run the examples to verify functionality:

```bash
cd examples
python example_regression_pipeline.py
python example_classification_pipeline.py
```

Both examples should complete without errors and produce:
- Console output showing training progress and metrics
- Saved experiment folders with all artifacts
- Model comparison results

## Dependencies

No new dependencies added. All features use existing packages:
- scikit-learn (already required)
- xgboost (already required)
- lightgbm (already required)
- numpy, pandas, scipy (already required)

## Files Modified

- `src/pharmatoxai/training.py` - Added model registries, enhanced save functions
- `src/pharmatoxai/evaluation.py` - Added overfitting detection, class imbalance checks

## Files Created

- `examples/example_regression_pipeline.py` - Minimal regression example
- `examples/example_classification_pipeline.py` - Minimal classification example
- `examples/README.md` - Examples documentation
- `examples/.gitignore` - Ignore experiment outputs
- `REFACTORING_SUMMARY.md` - This file

## Design Principles

1. **Simple over clever** - Explicit, readable code
2. **Backward compatible** - No breaking changes to existing workflows
3. **Production ready** - Robust error handling, comprehensive metadata
4. **Scientific rigor** - Overfitting detection, imbalance checks, reproducibility
5. **Human readable** - Clear function names, concise comments, good examples

## Questions?

See `examples/` folder for working code demonstrating all features.
