# Multi-Model Training and Ensemble Usage Guide

This document demonstrates how to use the new multi-model training and ensemble functionality in PharmaToxAI.

## Overview

The new functionality provides three main functions:
1. `train_multiple_models()` - Train multiple models sequentially
2. `create_ensemble()` - Create an ensemble from trained models
3. `ensemble_predict_with_interval()` - Make predictions with confidence intervals

## Basic Usage

### 1. Train Multiple Models

Train multiple models on the same dataset:

```python
from pharmatoxai import train_multiple_models

# Train multiple models sequentially
models = train_multiple_models(
    X_train=X_train,
    y_train=y_train,
    model_types=['xgboost', 'random_forest', 'lasso', 'lgbm'],
    tune=True,  # Enable hyperparameter tuning
    transform_target=True,
    transform_method='yeojohnson',
    random_state=42
)

# Access individual models
xgb_model = models['xgboost']
rf_model = models['random_forest']
```

### 2. Create an Ensemble

Create an ensemble from all trained models or select specific ones:

```python
from pharmatoxai import create_ensemble

# Option A: Use all trained models
ensemble_all = create_ensemble(models)

# Option B: Select specific models for the ensemble
ensemble_selected = create_ensemble(
    models,
    model_names=['xgboost', 'random_forest', 'lgbm']
)
```

### 3. Make Predictions with Intervals

Generate predictions with confidence intervals:

```python
from pharmatoxai import ensemble_predict_with_interval

# Make predictions with 95% confidence intervals
results = ensemble_predict_with_interval(
    ensemble=ensemble_all,
    X=X_test,
    confidence=0.95,
    aggregation='mean'  # or 'median'
)

# Extract results
y_pred = results['predictions']
lower_bound = results['lower_bound']
upper_bound = results['upper_bound']
std_dev = results['std']

# Display predictions with intervals
for i in range(5):
    print(f"Sample {i}: {y_pred[i]:.2f} [{lower_bound[i]:.2f}, {upper_bound[i]:.2f}]")
```

## Complete Example

```python
import numpy as np
import pandas as pd
from pharmatoxai import (
    load_data,
    stdsmi,
    generate_fingerprints_dataframe,
    stratified_split,
    train_multiple_models,
    create_ensemble,
    ensemble_predict_with_interval
)

# Load and prepare data
df = load_data('datasets/solubility.csv')
df = stdsmi(df, smiles_col='SMILES')
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# Split data
train_idx, test_idx, train_df, test_df = stratified_split(
    df_feat, 
    target_col='LogS',
    test_size=0.2,
    random_state=42
)

X_train = train_df.drop(columns=['LogS'])
y_train = train_df['LogS']
X_test = test_df.drop(columns=['LogS'])
y_test = test_df['LogS']

# Train multiple models
models = train_multiple_models(
    X_train=X_train,
    y_train=y_train,
    model_types=['xgboost', 'random_forest', 'lasso', 'lgbm'],
    tune=True,
    transform_target=True,
    transform_method='yeojohnson',
    random_state=42
)

# Create ensemble with best performing models
ensemble = create_ensemble(
    models,
    model_names=['xgboost', 'lgbm']
)

# Make predictions with confidence intervals
results = ensemble_predict_with_interval(
    ensemble=ensemble,
    X=X_test,
    confidence=0.95,
    aggregation='mean'
)

# Evaluate ensemble performance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

print(f"Ensemble Performance:")
print(f"  R²:   {r2_score(y_test, results['predictions']):.4f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, results['predictions'])):.4f}")
print(f"  MAE:  {mean_absolute_error(y_test, results['predictions']):.4f}")

# Check prediction interval coverage
within_interval = np.sum(
    (y_test >= results['lower_bound']) & (y_test <= results['upper_bound'])
)
coverage = within_interval / len(y_test) * 100
print(f"  Interval coverage: {coverage:.1f}%")
```

## Advanced Features

### Compare Individual Models

Access individual model predictions to compare performance:

```python
individual_preds = results['individual_predictions']

for model_name, preds in individual_preds.items():
    r2 = r2_score(y_test, preds)
    print(f"{model_name}: R² = {r2:.4f}")
```

### Use Different Aggregation Methods

Choose between mean and median aggregation:

```python
# Mean aggregation (default)
results_mean = ensemble_predict_with_interval(
    ensemble=ensemble,
    X=X_test,
    aggregation='mean'
)

# Median aggregation (more robust to outliers)
results_median = ensemble_predict_with_interval(
    ensemble=ensemble,
    X=X_test,
    aggregation='median'
)
```

### Adjust Confidence Levels

Change the confidence level for prediction intervals:

```python
# 90% confidence interval (narrower)
results_90 = ensemble_predict_with_interval(
    ensemble=ensemble,
    X=X_test,
    confidence=0.90
)

# 99% confidence interval (wider)
results_99 = ensemble_predict_with_interval(
    ensemble=ensemble,
    X=X_test,
    confidence=0.99
)
```

## Benefits

1. **Simplified workflow**: Train multiple models with a single function call
2. **Flexibility**: Choose which models to include in the ensemble
3. **Uncertainty quantification**: Get prediction intervals that reflect model disagreement
4. **No code duplication**: Reuses existing `train_qsar_model()` function
5. **Robust predictions**: Ensemble averaging often improves generalization

## Notes

- All models are trained independently on the same data
- The prediction interval reflects uncertainty from model disagreement, not aleatory uncertainty
- When `tune=True`, each model performs its own hyperparameter search
- Models that fail to train are skipped automatically
- The function respects the existing API and conventions of PharmaToxAI
