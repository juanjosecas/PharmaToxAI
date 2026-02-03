# Training Module

## Overview

The `training` module provides unified functions for training and tuning QSAR/QSPR models. It supports both regression and classification tasks with automatic hyperparameter tuning, cross-validation, feature selection, and GPU detection. The module handles XGBoost, LightGBM, Random Forest, SVR, Lasso, Ridge, and other sklearn-compatible models.

## Theory

**Why Model Training with Hyperparameter Tuning?**

Machine learning models have hyperparameters that control their learning behavior. Poor hyperparameter choices can lead to underfitting (too simple) or overfitting (memorizing training data). Systematic tuning finds the optimal balance.

**GridSearchCV vs RandomizedSearchCV:**

1. **GridSearchCV**: Exhaustive search over a predefined parameter grid
   - Tests all possible combinations
   - Guarantees finding the best combination in the grid
   - Computationally expensive for large grids
   - Best for small parameter spaces or final tuning

2. **RandomizedSearchCV**: Samples random combinations from parameter distributions
   - Tests a fixed number of random combinations
   - More efficient for large parameter spaces
   - Can explore wider ranges with same computation
   - Good for initial exploration and high-dimensional spaces

**Cross-Validation:**

Cross-validation splits data into K folds and trains K models, each using K-1 folds for training and 1 for validation. This provides:
- Robust performance estimates (reduces variance from single split)
- Better generalization assessment
- Detection of overfitting (compare train vs validation metrics)

**Q² (Cross-Validated R²):**
In QSAR, Q² is the R² computed on validation folds during cross-validation. It estimates how well the model predicts unseen data. A good QSAR model typically has:
- Q² > 0.5 (acceptable predictive power)
- Small gap between R²_train and Q² (low overfitting)

**Feature Selection (RFE - Recursive Feature Elimination):**

RFE recursively removes least important features and evaluates model performance. This reduces overfitting, improves interpretability, and can improve predictive performance by removing noise features.

**Model Types:**

1. **Boosting** (XGBoost, LightGBM):
   - Sequential ensemble of weak learners
   - Excellent predictive performance
   - Handles non-linear relationships well
   - Requires careful tuning to avoid overfitting
   - GPU acceleration available

2. **Random Forest**:
   - Parallel ensemble of decision trees
   - Robust to overfitting
   - Works well with default parameters
   - Less sensitive to scaling

3. **Support Vector Machines** (SVR):
   - Kernel-based method for non-linear regression
   - Good for small-medium datasets
   - Requires feature scaling
   - RBF kernel for non-linear patterns

4. **Linear Models** (Lasso, Ridge, ElasticNet):
   - Fast and interpretable
   - Good for linear relationships
   - Lasso performs feature selection
   - Ridge prevents overfitting
   - ElasticNet combines both penalties

## Main Functions

### `train_qsar_regression()`

Unified training function for QSAR regression with automatic hyperparameter tuning, cross-validation, and optional feature selection.

**Parameters:**
- `X` (pd.DataFrame): Feature matrix (descriptor or fingerprint columns)
- `y` (pd.Series): Target variable (continuous values)
- `model_type` (str): Model type to train. Options:
  - `'xgboost'`: XGBoost regressor (default: n_estimators=100, max_depth=5)
  - `'lgbm'`: LightGBM regressor
  - `'random_forest'`: Random Forest regressor
  - `'svr'`: Support Vector Regressor (requires scaling)
  - `'lasso'`: Lasso regression (L1 regularization)
  - `'ridge'`: Ridge regression (L2 regularization)
  - `'elasticnet'`: ElasticNet (L1 + L2 regularization)
  - Default: `'random_forest'`
- `cv` (int): Number of cross-validation folds. Default: `5`
- `cv_repeats` (int): Number of repetitions for RepeatedKFold. Default: `1`
- `scoring` (str): Scoring metric for hyperparameter selection. Default: `'neg_mean_absolute_error'`
- `random_state` (int): Random seed for reproducibility. Default: `42`
- `early_stopping_rounds` (int, optional): Early stopping for boosting models. Default: `None`
- `validation_fraction` (float): Fraction of training data for early stopping validation. Default: `0.2`
- `max_features_cap` (int, optional): Maximum number of features to keep after RFE. Default: `None`
- `run_rfe` (bool): Whether to perform Recursive Feature Elimination. Default: `False`
- `rfe_estimator` (str, optional): Estimator for RFE. Options: `'lasso'`, `'elasticnet'`. Required if `run_rfe=True`
- `rfe_step` (float): Fraction of features to remove at each RFE step. Default: `0.1`
- `rfe_min_features` (int, optional): Minimum number of features to keep in RFE. Default: `None`
- `target_transform` (str | object | None): Target transformation. Options:
  - `None`: No transformation
  - `'log1p'`: Log(1+y) transformation
  - `'yeojohnson'`: Yeo-Johnson power transformation
  - `'auto'`: Automatically detect best transformation
  - sklearn transformer object
  - Default: `None`
- `tune` (bool): Whether to perform hyperparameter tuning. Default: `True`
- `search` (str): Search strategy. Options: `'grid'`, `'random'`, `'none'`. Default: `'random'`
- `n_iter` (int): Number of iterations for random search. Default: `30`
- `n_jobs` (int): Number of parallel jobs. Use `-1` for all CPU cores. Default: `-1`
- `estimator_kwargs` (dict, optional): Additional parameters passed to base estimator
- `search_kwargs` (dict, optional): Additional parameters passed to search CV

**Returns:**
- `dict`: Dictionary containing:
  - `'model'`: Trained model (best estimator from CV search)
  - `'cv_results'`: Cross-validation results
  - `'selected_features'`: List of selected feature names (after RFE if applied)
  - `'scaler'`: Feature scaler (if used)
  - `'target_transformer'`: Target transformer (if used)
  - `'metadata'`: Training metadata (parameters, timing, etc.)

**Example:**
```python
from pharmatoxai.training import train_qsar_regression
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe

# Load and prepare data
df = load_data('data.csv')
df = standard_smiles(df, smiles_col='SMILES')
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# Prepare features and target
X = df_feat.filter(like='MorganFP_')
y = df_feat['Activity']

# Basic training with Random Forest
result = train_qsar_regression(
    X, y,
    model_type='random_forest',
    cv=5,
    tune=True,
    search='random',
    n_iter=30
)
model = result['model']
print(f"Best parameters: {model.best_params_}")

# Training with XGBoost and early stopping
result = train_qsar_regression(
    X, y,
    model_type='xgboost',
    cv=5,
    early_stopping_rounds=10,
    validation_fraction=0.2,
    tune=True,
    search='random'
)

# Training with feature selection (RFE)
result = train_qsar_regression(
    X, y,
    model_type='random_forest',
    run_rfe=True,
    rfe_estimator='lasso',
    rfe_step=0.1,
    rfe_min_features=50,
    max_features_cap=200
)
print(f"Selected features: {len(result['selected_features'])}")

# Training with target transformation
result = train_qsar_regression(
    X, y,
    model_type='random_forest',
    target_transform='auto',  # Auto-detect best transformation
    cv=5
)

# SVR with grid search (smaller parameter space)
result = train_qsar_regression(
    X, y,
    model_type='svr',
    tune=True,
    search='grid',  # Exhaustive grid search
    cv=3
)

# Lasso with custom parameters
result = train_qsar_regression(
    X, y,
    model_type='lasso',
    tune=True,
    estimator_kwargs={'max_iter': 5000},
    cv=5
)
```

**Parameter Grids (Default):**

XGBoost and LightGBM:
```python
{
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1]
}
```

Random Forest:
```python
{
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15]
}
```

SVR:
```python
{
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear']
}
```

Lasso:
```python
{
    'alpha': [0.001, 0.01, 0.1, 1]
}
```

ElasticNet:
```python
{
    'alpha': [0.001, 0.01, 0.1],
    'l1_ratio': [0.25, 0.5, 0.75]
}
```

### `cross_validate_model()`

Perform cross-validation on a trained model and return detailed metrics for each fold.

**Parameters:**
- `model` (Any): Trained sklearn-compatible model
- `X` (pd.DataFrame): Feature matrix
- `y` (pd.Series): Target variable
- `cv` (int | object): Number of folds or custom CV splitter. Default: `5`
- `kfold_shuffle` (bool): Whether to shuffle data in KFold. Default: `True`
- `return_train_score` (bool): Whether to compute training scores. Default: `True`
- `verbose` (int): Verbosity level. Default: `1`
- `return_estimator` (bool): Whether to return fitted estimators. Default: `True`

**Returns:**
- `dict`: Dictionary with:
  - `'summary'`: DataFrame with mean and std of metrics
  - `'detailed'`: Dict of DataFrames (one per metric) with fold-wise scores
  - `'cv_objects'`: Raw sklearn cross_validate results

**Metrics Computed:**
- R² (coefficient of determination)
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- Explained Variance
- Overfitting gap (R²_train - R²_test)

**Example:**
```python
from pharmatoxai.training import cross_validate_model
from sklearn.ensemble import RandomForestRegressor

# Train a model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Cross-validate
results = cross_validate_model(
    model,
    X_train,
    y_train,
    cv=5,
    kfold_shuffle=True
)

# View summary
print(results['summary'])
# Output:
#       Metric  Test_Mean  Test_Std  Train_Mean  Overfitting(Gap)
# 0        R²      0.721     0.045       0.892              0.171
# 1      RMSE      0.843     0.103       0.521                  -
# 2       MAE      0.672     0.089       0.421                  -
# 3   MAPE(%)     12.451     2.341       8.123                  -
# 4  Expl.Var      0.725     0.043       0.894                  -

# View per-fold R² scores
print(results['detailed']['r2'])
#    fold  train_score  test_score
# 0     1        0.891       0.735
# 1     2        0.898       0.711
# 2     3        0.885       0.723
# 3     4        0.894       0.709
# 4     5        0.892       0.727

# QSAR quality check
q2 = results['detailed']['r2']['test_score'].mean()
print(f"Q² = {q2:.3f}")
if q2 > 0.5:
    print("Model has acceptable predictive power")
```

### `detect_gpu_support()`

Check if GPU acceleration is available for the specified model type.

**Parameters:**
- `model_type` (str): Model type to check (`'xgboost'`, `'lgbm'`)
- `verbose` (bool): Print detection details. Default: `True`

**Returns:**
- `bool`: True if GPU is available and working

**Example:**
```python
from pharmatoxai.training import detect_gpu_support

# Check XGBoost GPU support
if detect_gpu_support('xgboost', verbose=True):
    print("Training with GPU acceleration")
    result = train_qsar_regression(
        X, y,
        model_type='xgboost',
        estimator_kwargs={'tree_method': 'gpu_hist'}
    )
else:
    print("Training with CPU")
    result = train_qsar_regression(
        X, y,
        model_type='xgboost'
    )
```

## Common Use Cases

### Basic Training Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import stratified_split
from pharmatoxai.training import train_qsar_regression
from pharmatoxai.evaluation import evaluate_model

# 1. Load and curate data
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')

# 2. Generate features
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# 3. Split data
X = df_feat.filter(like='MorganFP_')
y = df_feat['Activity']
train_idx, test_idx, X_train, X_test = stratified_split(
    df_feat, target_col='Activity', test_size=0.2
)
y_train = df_feat.loc[train_idx, 'Activity']
y_test = df_feat.loc[test_idx, 'Activity']

# 4. Train model with hyperparameter tuning
result = train_qsar_regression(
    X_train,
    y_train,
    model_type='xgboost',
    cv=5,
    tune=True,
    search='random',
    n_iter=50
)
model = result['model']

# 5. Evaluate on test set
metrics = evaluate_model(model, X_test, y_test)
print(metrics)
```

### Comparing Multiple Models

```python
from pharmatoxai.training import train_qsar_regression

models_to_test = ['xgboost', 'random_forest', 'svr', 'lasso']
results = {}

for model_type in models_to_test:
    print(f"\nTraining {model_type}...")
    result = train_qsar_regression(
        X_train,
        y_train,
        model_type=model_type,
        cv=5,
        tune=True,
        search='random',
        n_iter=30
    )
    
    # Store model and evaluate
    model = result['model']
    test_metrics = evaluate_model(model, X_test, y_test)
    
    results[model_type] = {
        'model': model,
        'cv_score': result['cv_results']['best_score_'],
        'test_r2': test_metrics['R2'],
        'test_rmse': test_metrics['RMSE']
    }

# Compare results
import pandas as pd
comparison = pd.DataFrame({
    name: {
        'CV_Score': res['cv_score'],
        'Test_R2': res['test_r2'],
        'Test_RMSE': res['test_rmse']
    }
    for name, res in results.items()
}).T
print(comparison.sort_values('Test_R2', ascending=False))
```

### Feature Selection with RFE

```python
from pharmatoxai.training import train_qsar_regression

# Initial training with all features
result_full = train_qsar_regression(
    X_train,
    y_train,
    model_type='random_forest',
    cv=5,
    run_rfe=False
)
print(f"All features: {X_train.shape[1]}")

# Training with RFE
result_rfe = train_qsar_regression(
    X_train,
    y_train,
    model_type='random_forest',
    cv=5,
    run_rfe=True,
    rfe_estimator='lasso',
    rfe_step=0.15,  # Remove 15% of features per iteration
    rfe_min_features=50,
    max_features_cap=200
)

selected = result_rfe['selected_features']
print(f"Selected features: {len(selected)}")
print(f"Feature reduction: {(1 - len(selected)/X_train.shape[1])*100:.1f}%")

# Compare performance
model_full = result_full['model']
model_rfe = result_rfe['model']

metrics_full = evaluate_model(model_full, X_test, y_test)
metrics_rfe = evaluate_model(model_rfe, X_test[selected], y_test)

print(f"\nFull model R²: {metrics_full['R2']:.3f}")
print(f"RFE model R²:  {metrics_rfe['R2']:.3f}")
```

### Target Transformation for Non-Normal Data

```python
from pharmatoxai.training import train_qsar_regression
import matplotlib.pyplot as plt

# Check target distribution
plt.hist(y_train, bins=50)
plt.title('Original Target Distribution')
plt.show()

# Train with automatic transformation detection
result = train_qsar_regression(
    X_train,
    y_train,
    model_type='random_forest',
    target_transform='auto',  # Automatically detect best transformation
    cv=5
)

print(f"Selected transformation: {result['metadata'].get('target_transformer')}")

# Or specify transformation manually
result_log = train_qsar_regression(
    X_train,
    y_train,
    model_type='random_forest',
    target_transform='log1p',  # Log(1+y)
    cv=5
)

# Note: Predictions are automatically back-transformed
model = result['model']
y_pred = model.predict(X_test)
# y_pred is in original scale, not log scale
```

## Best Practices

1. **Always use cross-validation**: Don't rely on a single train-test split for hyperparameter tuning
2. **Start with Random Search**: More efficient than grid search for exploration
3. **Check for overfitting**: Monitor gap between training and validation metrics
4. **Use appropriate scoring**: MAE is more robust to outliers than MSE/RMSE
5. **Feature selection carefully**: RFE can improve models but may discard useful features
6. **Transform skewed targets**: Log or Yeo-Johnson transformations often improve performance
7. **Scale for kernel methods**: SVR requires scaled features
8. **Early stopping for boosting**: Prevents overfitting in XGBoost/LightGBM
9. **Set random_state**: Ensures reproducibility across runs
10. **Use stratified splits**: Preserves target distribution in train/test sets

## Hyperparameter Tuning Tips

**When to use Grid Search:**
- Small parameter space (< 100 combinations)
- Final refinement around known good values
- Need guaranteed optimal within grid

**When to use Random Search:**
- Large parameter space (> 100 combinations)
- Initial exploration
- Limited computational budget

**How many iterations?**
- Random search: 30-50 for quick exploration, 100+ for thorough tuning
- Grid search: Depends on grid size, use `estimate_grid_size()` to check

**Scoring metrics:**
- `'neg_mean_absolute_error'`: Robust to outliers (recommended)
- `'neg_mean_squared_error'`: Penalizes large errors more
- `'r2'`: Interpretable but can be misleading with outliers

## Integration with Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles, remove_outliers
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.feature_cleaning import clean_features
from pharmatoxai.splitting import scaffold_split
from pharmatoxai.training import train_qsar_regression
from pharmatoxai.evaluation import evaluate_model

# Complete QSAR workflow
df = load_data('molecules.csv')

# 1. Curation
df = standard_smiles(df, smiles_col='SMILES', deduplicate=True)
df = remove_outliers(df, target_col='Activity', method='iqr')

# 2. Featurization
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# 3. Feature cleaning
X = df_feat.filter(like='MorganFP_')
y = df_feat['Activity']
X_clean, removed = clean_features(X, y, method='auto')

# 4. Split (scaffold split to avoid data leakage)
train_idx, test_idx, _, _ = scaffold_split(
    df_feat, 
    smiles_col='SMILES_clean',
    test_size=0.2
)
X_train, X_test = X_clean.iloc[train_idx], X_clean.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# 5. Train with comprehensive settings
result = train_qsar_regression(
    X_train,
    y_train,
    model_type='xgboost',
    cv=5,
    tune=True,
    search='random',
    n_iter=50,
    target_transform='auto',
    run_rfe=False,
    early_stopping_rounds=10,
    scoring='neg_mean_absolute_error',
    random_state=42
)

# 6. Evaluate
model = result['model']
metrics = evaluate_model(model, X_test, y_test)
print(f"Test R²: {metrics['R2']:.3f}")
print(f"Test RMSE: {metrics['RMSE']:.3f}")
```

## Common Issues and Solutions

**Issue**: Training is very slow
- **Solution**: Use `n_jobs=-1` for parallel processing, reduce `n_iter` for random search, use smaller CV folds

**Issue**: High overfitting (large train-test gap)
- **Solution**: Use RFE to reduce features, increase regularization (smaller `C` for SVR, larger `alpha` for Lasso), use early stopping for boosting models

**Issue**: Poor CV performance but good test performance (or vice versa)
- **Solution**: Use more CV folds (cv=10), use RepeatedKFold (cv_repeats=3), check for data leakage

**Issue**: SVR training fails or gives poor results
- **Solution**: Ensure features are scaled (happens automatically), reduce feature dimensionality, try different kernels

**Issue**: RFE removes too many features
- **Solution**: Set `rfe_min_features` to a reasonable minimum, adjust `rfe_step` to smaller value (0.05), set `max_features_cap`

**Issue**: GPU not being used
- **Solution**: Check GPU availability with `detect_gpu_support()`, install GPU-enabled packages, set `tree_method='gpu_hist'` in `estimator_kwargs`
