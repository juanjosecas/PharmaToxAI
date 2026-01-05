# Classification vs Regression: Side-by-Side Comparison

This document shows the parallel structure between regression and classification modules in PharmaToxAI.

## Module Structure

| Regression | Classification | Purpose |
|-----------|---------------|---------|
| `training.py` | `training_classification.py` | Model training |
| `evaluation.py` | `evaluation_classification.py` | Model evaluation |

## Training Functions

### Main Training

| Regression | Classification |
|-----------|---------------|
| `train_qsar_model()` | `train_classification_model()` |

Both provide:
- Automatic preprocessing
- Kurtosis-based scaler selection
- Optional RFE
- Hyperparameter tuning
- Multiple model types

**Example:**
```python
# Regression
model = train_qsar_model(X, y, model_type='xgboost', tune=True)

# Classification
model = train_classification_model(X, y, model_type='xgboost', tune=True)
```

### Simplified Training

| Regression | Classification |
|-----------|---------------|
| `train_model()` | `train_model_classification()` |

**Example:**
```python
# Regression
model = train_model(X, y, model_type='random_forest')

# Classification
model = train_model_classification(X, y, model_type='random_forest')
```

### Grid Search

| Regression | Classification |
|-----------|---------------|
| `grid_search_cv()` | `grid_search_cv_classification()` |

**Example:**
```python
# Regression
model, params = grid_search_cv(X, y, model_type='xgboost')

# Classification
model, params = grid_search_cv_classification(X, y, model_type='xgboost')
```

### Cross-Validation

| Regression | Classification |
|-----------|---------------|
| `cross_validate_model()` | `cross_validate_classification()` |

**Example:**
```python
# Regression
results = cross_validate_model(model, X, y, cv=5)

# Classification
results = cross_validate_classification(model, X, y, cv=5)
```

### Experiment Management

| Regression | Classification |
|-----------|---------------|
| `save_experiment()` | `save_classification_experiment()` |
| `load_experiment()` | `load_classification_experiment()` |

## Evaluation Functions

### Main Evaluation

| Regression | Classification |
|-----------|---------------|
| `evaluate_model()` | `evaluate_classification_model()` |

**Example:**
```python
# Regression
metrics = evaluate_model(model, X_test, y_test)
# Returns: R², RMSE, MAE, CCC, Pearson_R, Spearman_R

# Classification
metrics = evaluate_classification_model(model, X_test, y_test)
# Returns: Accuracy, Precision, Recall, F1, ROC_AUC, MCC, Cohen_Kappa
```

### Metrics Calculation

| Regression | Classification |
|-----------|---------------|
| `calculate_metrics()` | `calculate_classification_metrics()` |

## Supported Models

### Regression Models
- XGBoost Regressor
- Random Forest Regressor
- Lasso
- Ridge
- SVR
- LightGBM Regressor

### Classification Models
- XGBoost Classifier
- Random Forest Classifier
- Logistic Regression
- SVC
- LightGBM Classifier

## Model Type Strings

| Model Type | Regression | Classification |
|-----------|-----------|---------------|
| XGBoost | `'xgboost'` | `'xgboost'` |
| Random Forest | `'random_forest'` | `'random_forest'` |
| Linear | `'lasso'` / `'ridge'` | `'logistic'` |
| SVM | `'svr'` | `'svc'` |
| LightGBM | `'lgbm'` | `'lgbm'` |

## Complete Workflow Comparison

### Regression Workflow
```python
# 1. Load data
df = pharmatoxai.load_data('data.csv')
df = pharmatoxai.stdsmi(df, smiles_col='SMILES')

# 2. Featurization
df_feat = pharmatoxai.generate_fingerprints_dataframe(
    df, smiles_col='SMILES_clean'
)

# 3. Split
train_idx, test_idx, train_df, test_df = pharmatoxai.scaffold_split(
    df_feat, target_col='LogP'
)

X_train = train_df.filter(regex='^MorganFP_')
y_train = train_df['LogP']
X_test = test_df.filter(regex='^MorganFP_')
y_test = test_df['LogP']

# 4. Train
model = pharmatoxai.train_qsar_model(
    X_train, y_train, model_type='xgboost', tune=True
)

# 5. Cross-validation
cv_results = pharmatoxai.cross_validate_model(model, X_train, y_train, cv=5)

# 6. Evaluate
metrics = pharmatoxai.evaluate_model(model, X_test, y_test)
print(f"Test R²: {metrics['R2']:.4f}")
print(f"Test RMSE: {metrics['RMSE']:.4f}")

# 7. Save
pharmatoxai.save_experiment(
    model, X_train, X_test, y_train, y_test,
    cv_results=cv_results,
    experiment_name='regression_model'
)
```

### Classification Workflow
```python
# 1. Load data
df = pharmatoxai.load_data('data.csv')
df = pharmatoxai.stdsmi(df, smiles_col='SMILES')

# 2. Featurization
df_feat = pharmatoxai.generate_fingerprints_dataframe(
    df, smiles_col='SMILES_clean'
)

# 3. Split
train_idx, test_idx, train_df, test_df = pharmatoxai.scaffold_split(
    df_feat, target_col='Activity'
)

X_train = train_df.filter(regex='^MorganFP_')
y_train = train_df['Activity']
X_test = test_df.filter(regex='^MorganFP_')
y_test = test_df['Activity']

# 4. Train
model = pharmatoxai.train_classification_model(
    X_train, y_train, model_type='xgboost', tune=True
)

# 5. Cross-validation
cv_results = pharmatoxai.cross_validate_classification(model, X_train, y_train, cv=5)

# 6. Evaluate
metrics = pharmatoxai.evaluate_classification_model(model, X_test, y_test)
print(f"Test ROC-AUC: {metrics['ROC_AUC']:.4f}")
print(f"Test F1: {metrics['F1']:.4f}")

# 7. Save
pharmatoxai.save_classification_experiment(
    model, X_train, X_test, y_train, y_test,
    cv_results=cv_results,
    experiment_name='classification_model'
)
```

## Key Differences

### Metrics

**Regression:**
- R² (R-squared)
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- CCC (Concordance Correlation Coefficient)
- Pearson correlation
- Spearman correlation

**Classification:**
- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- MCC (Matthews Correlation Coefficient)
- Cohen's Kappa

### Additional Classification Features

Classification modules include additional utilities not present in regression:

1. **Confusion Matrix**
   ```python
   cm = pharmatoxai.get_confusion_matrix(y_true, y_pred)
   ```

2. **ROC/PR Curves**
   ```python
   fpr, tpr, thresh = pharmatoxai.calculate_roc_curve(y_true, y_proba)
   ```

3. **Threshold Optimization**
   ```python
   optimal_thresh, fpr, tpr = pharmatoxai.optimal_threshold_roc(y_true, y_proba)
   ```

4. **Calibration Metrics**
   ```python
   brier = pharmatoxai.brier_score(y_true, y_proba)
   ece = pharmatoxai.expected_calibration_error(y_true, y_proba)
   ```

5. **Multiclass Support**
   ```python
   metrics = pharmatoxai.multiclass_metrics(y_true, y_pred, y_proba)
   ```

## Design Principles

Both regression and classification modules follow the same principles:

1. **Simplicity**: Plain functions, no classes
2. **Explicitness**: No hidden behavior
3. **Consistency**: Parallel API structure
4. **Documentation**: Complete docstrings
5. **Reproducibility**: Experiment saving/loading
6. **Flexibility**: Multiple models and options

## Import Pattern

```python
# All functions accessible from top-level
from pharmatoxai import (
    # Regression
    train_qsar_model,
    evaluate_model,
    cross_validate_model,
    
    # Classification
    train_classification_model,
    evaluate_classification_model,
    cross_validate_classification,
)
```

## Summary

The classification modules provide a complete parallel implementation to the regression modules, maintaining:
- Consistent naming patterns
- Similar function signatures
- Equivalent preprocessing steps
- Same level of automation
- Comparable documentation
- Matching code style

This makes it easy to switch between regression and classification tasks within the same project.
