# Classification Module Documentation

## Overview

PharmaToxAI now includes complete classification support, mirroring the existing regression functionality. The classification modules provide the same simple, explicit, and auditable code structure for binary and multiclass classification problems in QSAR/ADMET modeling.

## New Modules

### 1. `training_classification.py`

Functions for training classification models with automatic preprocessing and hyperparameter tuning.

#### Main Functions

**`train_classification_model(X, y, model_type='xgboost', run_rfe=False, tune=True, random_state=42)`**

Advanced classification model training with automatic preprocessing.

- **Features:**
  - Kurtosis-based scaler selection (RobustScaler vs StandardScaler)
  - Automatic variance filtering
  - Optional RFE feature selection
  - GridSearchCV hyperparameter tuning
  - Supports: XGBoost, Random Forest, SVC, Logistic Regression, LightGBM

- **Example:**
```python
from pharmatoxai import train_classification_model

model = train_classification_model(
    X_train, y_train,
    model_type='xgboost',
    tune=True,
    random_state=42
)
```

**`train_model_classification(X_train, y_train, model_type='random_forest', tune=True, **kwargs)`**

Simplified classification model training.

- **Example:**
```python
from pharmatoxai import train_model_classification

model = train_model_classification(
    X_train, y_train,
    model_type='random_forest',
    tune=True
)
```

**`grid_search_cv_classification(X_train, y_train, model_type, param_grid=None, cv=5, scoring='roc_auc')`**

Perform grid search with cross-validation for hyperparameter tuning.

**`cross_validate_classification(model, X, y, cv=5, return_train_score=True)`**

Perform cross-validation with multiple classification metrics.

**`save_classification_experiment(model, X_train, X_test, y_train, y_test, ...)`**

Save complete experiment for reproducibility.

**`load_classification_experiment(experiment_path, print_info=False)`**

Load saved experiment.

### 2. `evaluation_classification.py`

Functions for evaluating classification models with comprehensive metrics.

#### Main Functions

**`calculate_classification_metrics(y_true, y_pred, y_proba=None, average='binary')`**

Compute common classification metrics.

- **Returns:** Dict with Accuracy, Balanced Accuracy, Precision, Recall, F1, MCC, Cohen's Kappa, ROC-AUC, PR-AUC

- **Example:**
```python
from pharmatoxai import calculate_classification_metrics

metrics = calculate_classification_metrics(y_true, y_pred, y_proba)
```

**`evaluate_classification_model(model, X_test, y_test, average='binary')`**

Evaluate a fitted classification model on test set.

**`print_classification_report(y_true, y_pred, y_proba=None, target_names=None)`**

Print formatted classification report with confusion matrix and additional metrics.

**`get_confusion_matrix(y_true, y_pred, labels=None)`**

Get confusion matrix as pandas DataFrame.

#### ROC/PR Curve Functions

**`calculate_roc_curve(y_true, y_proba)`**

Calculate ROC curve coordinates (fpr, tpr, thresholds).

**`calculate_precision_recall_curve(y_true, y_proba)`**

Calculate precision-recall curve coordinates.

#### Threshold Optimization

**`optimal_threshold_roc(y_true, y_proba)`**

Find optimal threshold using Youden's J statistic.

**`optimal_threshold_f1(y_true, y_proba, beta=1.0)`**

Find optimal threshold using F-beta score.

#### Additional Utilities

**`sensitivity_specificity(y_true, y_pred)`**

Calculate sensitivity (recall) and specificity.

**`multiclass_metrics(y_true, y_pred, y_proba=None, target_names=None)`**

Comprehensive metrics for multiclass classification.

**`classification_threshold_analysis(y_true, y_proba, thresholds=None)`**

Analyze performance across different thresholds.

**`brier_score(y_true, y_proba)`**

Calculate Brier score for probability predictions.

**`expected_calibration_error(y_true, y_proba, n_bins=10)`**

Calculate Expected Calibration Error (ECE).

## Supported Models

All models support both binary and multiclass classification:

1. **XGBoost Classifier** - `model_type='xgboost'`
2. **Random Forest Classifier** - `model_type='random_forest'`
3. **Support Vector Classifier** - `model_type='svc'`
4. **Logistic Regression** - `model_type='logistic'`
5. **LightGBM Classifier** - `model_type='lgbm'`

## Complete Workflow Example

```python
import pharmatoxai

# 1. Load and curate data
df = pharmatoxai.load_data('your_data.csv')
df = pharmatoxai.stdsmi(df, smiles_col='SMILES')

# 2. Generate fingerprints
df_feat = pharmatoxai.generate_fingerprints_dataframe(
    df, smiles_col='SMILES_clean', radius=2, n_bits=2048
)

# 3. Split by scaffold (avoid data leakage)
train_idx, test_idx, train_df, test_df = pharmatoxai.scaffold_split(
    df_feat, target_col='Activity'
)

X_train = train_df.filter(regex='^MorganFP_')
y_train = train_df['Activity']
X_test = test_df.filter(regex='^MorganFP_')
y_test = test_df['Activity']

# 4. Train classifier with automatic preprocessing
model = pharmatoxai.train_classification_model(
    X_train, y_train,
    model_type='xgboost',
    tune=True,
    random_state=42
)

# 5. Cross-validation
cv_results = pharmatoxai.cross_validate_classification(
    model, X_train, y_train, cv=5
)

# 6. Evaluate on test set
metrics = pharmatoxai.evaluate_classification_model(model, X_test, y_test)
print(f"Test ROC-AUC: {metrics['ROC_AUC']:.4f}")

# 7. Detailed report
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

pharmatoxai.print_classification_report(
    y_test.values, y_pred, y_proba,
    target_names=['Inactive', 'Active']
)

# 8. Save experiment
pharmatoxai.save_classification_experiment(
    model=model,
    X_train=X_train, X_test=X_test,
    y_train=y_train, y_test=y_test,
    cv_results=cv_results,
    experiment_name='my_classification_model'
)
```

## Key Features

### 1. Automatic Preprocessing

- **Kurtosis-based scaler selection**: Automatically chooses RobustScaler (for heavy-tailed distributions) or StandardScaler
- **Variance filtering**: Removes near-zero variance features
- **Optional RFE**: Recursive feature elimination for feature selection

### 2. Hyperparameter Tuning

All models support automatic hyperparameter tuning via GridSearchCV:

```python
# Get default parameter grids
params = pharmatoxai.get_default_params_classification('xgboost')

# Custom grid search
model, best_params = pharmatoxai.grid_search_cv_classification(
    X_train, y_train,
    model_type='xgboost',
    param_grid={'max_depth': [3, 5, 7], 'learning_rate': [0.01, 0.1]},
    cv=5,
    scoring='roc_auc'
)
```

### 3. Comprehensive Evaluation

Multiple metrics are computed automatically:

- **Basic**: Accuracy, Balanced Accuracy
- **Per-class**: Precision, Recall, F1-score
- **Ranking**: ROC-AUC, PR-AUC
- **Agreement**: MCC, Cohen's Kappa
- **Calibration**: Brier score, ECE

### 4. Threshold Optimization

Find optimal classification thresholds:

```python
# Using ROC curve (Youden's J statistic)
optimal_thresh, fpr, tpr = pharmatoxai.optimal_threshold_roc(y_true, y_proba)

# Using F1 score
optimal_thresh, f1 = pharmatoxai.optimal_threshold_f1(y_true, y_proba)
```

### 5. Multiclass Support

All functions support multiclass classification:

```python
# For multiclass problems
metrics = pharmatoxai.multiclass_metrics(
    y_true, y_pred, y_proba,
    target_names=['Class_A', 'Class_B', 'Class_C']
)
```

## Example Notebook

See `notebooks/05_Classification_Example.ipynb` for a complete demonstration of the classification workflow.

## Comparison with Regression Modules

| Feature | Regression | Classification |
|---------|-----------|----------------|
| Main training function | `train_qsar_model()` | `train_classification_model()` |
| Simplified training | `train_model()` | `train_model_classification()` |
| Grid search | `grid_search_cv()` | `grid_search_cv_classification()` |
| Cross-validation | `cross_validate_model()` | `cross_validate_classification()` |
| Evaluation | `evaluate_model()` | `evaluate_classification_model()` |
| Metrics | R², RMSE, MAE, CCC | Accuracy, F1, ROC-AUC, MCC |
| Save experiment | `save_experiment()` | `save_classification_experiment()` |

## Notes

1. **Simplicity**: All functions follow the same simple, functional patterns as regression modules
2. **No Classes**: Following repository conventions, all functionality is provided through plain functions
3. **Explicit**: No magic behavior - all preprocessing and transformations are explicit
4. **Documented**: Every function has complete docstrings
5. **Tested**: All functions have been tested with synthetic data

## Future Enhancements

Potential additions (not implemented yet):

- SHAP values for feature importance
- Class imbalance handling (SMOTE, class weights)
- Cost-sensitive learning
- Ensemble methods (stacking, voting)
- Probability calibration (Platt scaling, isotonic regression)
