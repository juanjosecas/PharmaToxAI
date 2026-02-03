# Evaluation Module

## Overview

The `evaluation` module provides comprehensive tools for evaluating QSAR/QSPR models, including regression and classification metrics, applicability domain (AD) assessment, and model validation utilities. It computes standard metrics (R², RMSE, MAE, CCC) and implements methods for detecting out-of-distribution predictions.

## Theory

**Why Model Evaluation Matters:**

Model evaluation assesses how well a model generalizes to unseen data. In QSAR/ADMET, poor evaluation leads to unreliable predictions that can waste resources or miss important safety signals.

**Regression Metrics:**

1. **R² (Coefficient of Determination)**:
   - Measures proportion of variance explained by the model
   - Range: -∞ to 1 (1 = perfect, 0 = baseline, <0 = worse than baseline)
   - Sensitive to outliers
   - QSAR guideline: R² > 0.6 acceptable, > 0.7 good

2. **RMSE (Root Mean Squared Error)**:
   - Average prediction error in original units
   - Penalizes large errors more than MAE
   - Same units as target variable
   - Lower is better

3. **MAE (Mean Absolute Error)**:
   - Average absolute prediction error
   - More robust to outliers than RMSE
   - Easier to interpret
   - Lower is better

4. **CCC (Concordance Correlation Coefficient)**:
   - Measures agreement between predicted and observed values
   - Accounts for both accuracy and precision
   - Range: -1 to 1 (1 = perfect agreement)
   - Stricter than R² (penalizes systematic bias)
   - QSAR guideline: CCC > 0.85 indicates good agreement

**Applicability Domain (AD):**

The applicability domain defines the chemical and feature space where a model can reliably make predictions. Predictions outside this domain are unreliable.

**Why AD Matters:**
- Prevents extrapolation to dissimilar molecules
- Identifies when predictions are uncertain
- Required by OECD QSAR principles
- Improves confidence in model deployment

**AD Methods:**

1. **Hotelling T² (Leverage)**:
   - Measures distance from centroid in feature space
   - Uses covariance matrix to account for feature correlations
   - Based on Mahalanobis distance
   - Formula: T² = x'Σ⁻¹x where Σ is covariance of training data
   - Threshold: χ² distribution with p degrees of freedom (p = # features)
   - Detects: Molecules in unusual feature space regions

2. **Robust Mahalanobis Distance (MD²)**:
   - Similar to T² but uses robust covariance estimation (MinCovDet)
   - More resistant to outliers in training data
   - Better for datasets with contaminated training data
   - Threshold: Empirical quantile (e.g., 97.5th percentile)
   - Detects: Statistical outliers in feature space

3. **k-Nearest Neighbors Distance (kNN)**:
   - Average Euclidean distance to k nearest training molecules
   - Simple and interpretable
   - Works well for local similarity assessment
   - Threshold: 95th percentile of training distances
   - Detects: Molecules far from any training example

**AD Workflow:**
1. Scale features (fit on training set)
2. Compute AD thresholds on scaled training data
3. Compute AD flags for test/new molecules
4. Mark predictions as unreliable if 2+ AD criteria violated

**Feature Scaling:**

Scaling is essential before AD calculation and for many models (SVR, neural networks).

Methods:
- **StandardScaler**: Mean=0, variance=1. Good for normally distributed features
- **RobustScaler**: Median=0, IQR=1. Robust to outliers
- **MinMaxScaler**: Range [0,1]. Preserves zero values

## Main Functions

### `evaluate_model()`

Evaluate a fitted regression model on a test set and return comprehensive metrics.

**Parameters:**
- `model` (Any): Fitted sklearn-compatible model
- `X` (pd.DataFrame): Feature matrix for evaluation
- `y` (pd.Series): True target values

**Returns:**
- `dict`: Dictionary with regression metrics:
  - `'R2'`: R-squared score
  - `'RMSE'`: Root mean squared error
  - `'MAE'`: Mean absolute error
  - `'CCC'`: Concordance correlation coefficient
  - `'MAPE'`: Mean absolute percentage error
  - `'sMAPE'`: Symmetric mean absolute percentage error
  - `'RMSLE'`: Root mean squared logarithmic error
  - `'Pearson_R'`: Pearson correlation coefficient
  - `'Spearman_R'`: Spearman rank correlation

**Example:**
```python
from pharmatoxai.evaluation import evaluate_model
from sklearn.ensemble import RandomForestRegressor

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate on test set
metrics = evaluate_model(model, X_test, y_test)
print(f"R²: {metrics['R2']:.3f}")
print(f"RMSE: {metrics['RMSE']:.3f}")
print(f"MAE: {metrics['MAE']:.3f}")
print(f"CCC: {metrics['CCC']:.3f}")

# Check QSAR quality criteria
if metrics['R2'] > 0.6 and metrics['CCC'] > 0.85:
    print("Model meets QSAR quality criteria")
```

### `scale_train_test()`

Scale training and test features using a shared scaler fitted on training data only.

**Parameters:**
- `X_train` (pd.DataFrame): Training features
- `X_test` (pd.DataFrame): Test features
- `scaler` (Any, optional): Scaler instance. If None, uses StandardScaler. Default: `None`

**Returns:**
- `tuple`: (Z_train, Z_test, scaler)
  - `Z_train` (np.ndarray): Scaled training features
  - `Z_test` (np.ndarray): Scaled test features
  - `scaler`: Fitted scaler object

**Example:**
```python
from pharmatoxai.evaluation import scale_train_test
from sklearn.preprocessing import StandardScaler, RobustScaler

# Default scaling (StandardScaler)
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)

# Custom scaler (more robust to outliers)
robust_scaler = RobustScaler()
Z_train, Z_test, scaler = scale_train_test(
    X_train, 
    X_test, 
    scaler=robust_scaler
)

# Reuse scaler for new data
Z_new = scaler.transform(X_new)
```

### `calibrate_ad_thresholds()`

Calibrate applicability domain thresholds from training data.

**Parameters:**
- `Z_train` (np.ndarray): Scaled training features
- `alpha` (float): Confidence level for thresholds (e.g., 0.975 for 97.5th percentile). Default: `0.975`
- `k` (int): Number of nearest neighbors for kNN distance. Default: `5`

**Returns:**
- `dict`: Dictionary with AD thresholds:
  - `'T2_emp'`: Empirical Hotelling T² threshold (α-quantile of training T²)
  - `'T2_theory'`: Theoretical T² threshold (χ² distribution)
  - `'MD2'`: Robust Mahalanobis distance threshold
  - `'KNN'`: k-nearest neighbors distance threshold (95th percentile)

**Example:**
```python
from pharmatoxai.evaluation import scale_train_test, calibrate_ad_thresholds

# Scale features
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)

# Calibrate AD thresholds on training data
thresholds = calibrate_ad_thresholds(
    Z_train,
    alpha=0.975,  # 97.5% confidence
    k=5
)

print("AD Thresholds:")
print(f"  T² (empirical): {thresholds['T2_emp']:.2f}")
print(f"  T² (theoretical): {thresholds['T2_theory']:.2f}")
print(f"  MD²: {thresholds['MD2']:.2f}")
print(f"  kNN: {thresholds['KNN']:.4f}")
```

### `applicability_domain_flags()`

Compute AD statistics and flags for test molecules.

**Parameters:**
- `Z_train` (np.ndarray): Scaled training features
- `Z_test` (np.ndarray): Scaled test features
- `thresholds` (dict): AD thresholds from `calibrate_ad_thresholds()`
- `k` (int): Number of nearest neighbors. Default: `5`

**Returns:**
- `pd.DataFrame`: DataFrame with columns:
  - `'T2'`: Hotelling T² statistic for each test molecule
  - `'T2_flag'`: Boolean flag (True if T² exceeds threshold)
  - `'MD2'`: Robust Mahalanobis distance
  - `'MD2_flag'`: Boolean flag (True if MD² exceeds threshold)
  - `'kNN'`: Mean kNN distance
  - `'kNN_flag'`: Boolean flag (True if kNN exceeds threshold)

**Example:**
```python
from pharmatoxai.evaluation import (
    scale_train_test,
    calibrate_ad_thresholds,
    applicability_domain_flags
)

# 1. Scale features
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)

# 2. Calibrate thresholds on training data
thresholds = calibrate_ad_thresholds(Z_train, alpha=0.975, k=5)

# 3. Compute AD flags for test set
ad_flags = applicability_domain_flags(
    Z_train,
    Z_test,
    thresholds,
    k=5
)

# 4. Analyze violations
ad_flags['AD_violations'] = ad_flags[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1)
ad_flags['OOD'] = ad_flags['AD_violations'] >= 2  # Out-of-domain if 2+ violations

print(f"Test molecules: {len(ad_flags)}")
print(f"T² violations: {ad_flags['T2_flag'].sum()}")
print(f"MD² violations: {ad_flags['MD2_flag'].sum()}")
print(f"kNN violations: {ad_flags['kNN_flag'].sum()}")
print(f"Out-of-domain (2+ violations): {ad_flags['OOD'].sum()}")

# 5. Flag unreliable predictions
reliable_mask = ~ad_flags['OOD']
print(f"Reliable predictions: {reliable_mask.sum()} ({reliable_mask.sum()/len(ad_flags)*100:.1f}%)")
```

### `concordance_correlation_coefficient()`

Compute the concordance correlation coefficient (CCC) between true and predicted values.

**Parameters:**
- `y_true` (np.ndarray): True target values
- `y_pred` (np.ndarray): Predicted values

**Returns:**
- `float`: CCC value (range: -1 to 1, higher is better)

**Theory:**
CCC combines accuracy (how close predictions are to true values) and precision (correlation). It penalizes systematic bias more than Pearson correlation.

**Example:**
```python
from pharmatoxai.evaluation import concordance_correlation_coefficient
import numpy as np

y_true = np.array([1.2, 2.5, 3.1, 4.8, 5.2])
y_pred = np.array([1.1, 2.6, 3.0, 4.9, 5.1])

ccc = concordance_correlation_coefficient(y_true, y_pred)
print(f"CCC: {ccc:.3f}")

# CCC interpretation
if ccc > 0.95:
    print("Excellent agreement")
elif ccc > 0.85:
    print("Good agreement")
elif ccc > 0.75:
    print("Moderate agreement")
else:
    print("Poor agreement")
```

## Common Use Cases

### Complete Evaluation Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import scaffold_split
from pharmatoxai.training import train_qsar_regression
from pharmatoxai.evaluation import (
    evaluate_model,
    scale_train_test,
    calibrate_ad_thresholds,
    applicability_domain_flags
)
import pandas as pd

# 1. Load and prepare data
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# 2. Split data
X = df_feat.filter(like='MorganFP_')
y = df_feat['Activity']
train_idx, test_idx, _, _ = scaffold_split(
    df_feat,
    smiles_col='SMILES_clean',
    test_size=0.2
)
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# 3. Train model
result = train_qsar_regression(
    X_train,
    y_train,
    model_type='xgboost',
    cv=5
)
model = result['model']

# 4. Evaluate model performance
metrics = evaluate_model(model, X_test, y_test)
print("\nModel Performance:")
print(f"  R²:   {metrics['R2']:.3f}")
print(f"  RMSE: {metrics['RMSE']:.3f}")
print(f"  MAE:  {metrics['MAE']:.3f}")
print(f"  CCC:  {metrics['CCC']:.3f}")

# 5. Applicability domain assessment
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)
thresholds = calibrate_ad_thresholds(Z_train, alpha=0.975, k=5)
ad_flags = applicability_domain_flags(Z_train, Z_test, thresholds, k=5)

# 6. Combine predictions with AD flags
y_pred = model.predict(X_test)
results_df = pd.DataFrame({
    'SMILES': df_feat.loc[test_idx, 'SMILES_clean'].values,
    'True': y_test.values,
    'Predicted': y_pred,
    'Error': y_pred - y_test.values,
    'T2': ad_flags['T2'].values,
    'T2_flag': ad_flags['T2_flag'].values,
    'MD2_flag': ad_flags['MD2_flag'].values,
    'kNN_flag': ad_flags['kNN_flag'].values
})
results_df['AD_violations'] = results_df[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1)
results_df['Reliable'] = results_df['AD_violations'] < 2

# 7. Summary statistics
print("\nApplicability Domain:")
print(f"  Total predictions: {len(results_df)}")
print(f"  Reliable (AD): {results_df['Reliable'].sum()} ({results_df['Reliable'].sum()/len(results_df)*100:.1f}%)")
print(f"  Out-of-domain: {(~results_df['Reliable']).sum()}")

# 8. Performance on reliable predictions only
reliable_metrics = evaluate_model(
    model,
    X_test[results_df['Reliable']],
    y_test[results_df['Reliable']]
)
print("\nPerformance on Reliable Predictions:")
print(f"  R²:   {reliable_metrics['R2']:.3f}")
print(f"  RMSE: {reliable_metrics['RMSE']:.3f}")
```

### Applicability Domain Visualization

```python
from pharmatoxai.evaluation import (
    scale_train_test,
    calibrate_ad_thresholds,
    applicability_domain_flags
)
import matplotlib.pyplot as plt
import numpy as np

# Compute AD
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)
thresholds = calibrate_ad_thresholds(Z_train)
ad_flags = applicability_domain_flags(Z_train, Z_test, thresholds)

# Plot T² distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# T² plot
axes[0].hist(ad_flags['T2'], bins=50, alpha=0.7, label='Test')
axes[0].axvline(thresholds['T2_emp'], color='red', linestyle='--', label='Threshold')
axes[0].set_xlabel('Hotelling T²')
axes[0].set_ylabel('Frequency')
axes[0].set_title('T² Distribution')
axes[0].legend()

# MD² plot
axes[1].hist(ad_flags['MD2'], bins=50, alpha=0.7, label='Test')
axes[1].axvline(thresholds['MD2'], color='red', linestyle='--', label='Threshold')
axes[1].set_xlabel('Mahalanobis Distance²')
axes[1].set_ylabel('Frequency')
axes[1].set_title('MD² Distribution')
axes[1].legend()

# kNN plot
axes[2].hist(ad_flags['kNN'], bins=50, alpha=0.7, label='Test')
axes[2].axvline(thresholds['KNN'], color='red', linestyle='--', label='Threshold')
axes[2].set_xlabel('k-NN Mean Distance')
axes[2].set_ylabel('Frequency')
axes[2].set_title('k-NN Distance Distribution')
axes[2].legend()

plt.tight_layout()
plt.show()

# Plot predictions colored by AD
ad_flags['OOD'] = (ad_flags[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1) >= 2)
y_pred = model.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(
    y_test[~ad_flags['OOD']], 
    y_pred[~ad_flags['OOD']], 
    alpha=0.6, 
    label='In domain',
    c='blue',
    s=30
)
plt.scatter(
    y_test[ad_flags['OOD']], 
    y_pred[ad_flags['OOD']], 
    alpha=0.6, 
    label='Out of domain',
    c='red',
    marker='x',
    s=50
)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', alpha=0.3)
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('Predictions with AD Flags')
plt.legend()
plt.tight_layout()
plt.show()
```

### Comparing AD Sensitivity

```python
from pharmatoxai.evaluation import (
    scale_train_test,
    calibrate_ad_thresholds,
    applicability_domain_flags
)

# Test different confidence levels
alphas = [0.90, 0.95, 0.975, 0.99]
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)

for alpha in alphas:
    thresholds = calibrate_ad_thresholds(Z_train, alpha=alpha)
    ad_flags = applicability_domain_flags(Z_train, Z_test, thresholds)
    
    violations = ad_flags[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1)
    ood = (violations >= 2).sum()
    
    print(f"\nAlpha = {alpha}")
    print(f"  Out-of-domain: {ood} ({ood/len(ad_flags)*100:.1f}%)")
    print(f"  T² threshold: {thresholds['T2_emp']:.2f}")
    print(f"  MD² threshold: {thresholds['MD2']:.2f}")
```

### External Validation with AD

```python
from pharmatoxai.evaluation import (
    scale_train_test,
    calibrate_ad_thresholds,
    applicability_domain_flags,
    evaluate_model
)

# Load external validation set
df_ext = load_data('external_validation.csv')
df_ext = standard_smiles(df_ext, smiles_col='SMILES')
df_ext_feat = generate_fingerprints_dataframe(df_ext, smiles_col='SMILES_clean')

X_ext = df_ext_feat.filter(like='MorganFP_')
y_ext = df_ext_feat['Activity']

# Scale using training scaler
Z_train, Z_ext, scaler = scale_train_test(X_train, X_ext)

# Apply AD from training set
thresholds = calibrate_ad_thresholds(Z_train)
ad_ext = applicability_domain_flags(Z_train, Z_ext, thresholds)

# Evaluate with AD filtering
ad_ext['OOD'] = (ad_ext[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1) >= 2)
reliable_mask = ~ad_ext['OOD']

print(f"External validation set: {len(X_ext)} molecules")
print(f"Within AD: {reliable_mask.sum()} ({reliable_mask.sum()/len(X_ext)*100:.1f}%)")

# Evaluate on reliable predictions
if reliable_mask.sum() > 0:
    metrics_ext = evaluate_model(
        model,
        X_ext[reliable_mask],
        y_ext[reliable_mask]
    )
    print(f"\nExternal validation (within AD):")
    print(f"  R²: {metrics_ext['R2']:.3f}")
    print(f"  RMSE: {metrics_ext['RMSE']:.3f}")
```

## Best Practices

1. **Always assess applicability domain**: Don't trust predictions for out-of-domain molecules
2. **Use scaffold split for training**: Prevents data leakage and gives realistic AD assessment
3. **Report AD statistics**: Include % of predictions within domain
4. **Multiple AD criteria**: Use at least 2 methods (T², kNN) and flag if both violated
5. **Calibrate on training only**: Never use test data to set AD thresholds
6. **Scale before AD**: All AD methods require scaled features
7. **Conservative thresholds**: Use α=0.975 or higher for safety-critical applications
8. **Visualize AD**: Plot distributions and flag violations
9. **External validation**: Test on truly external data with AD assessment
10. **Document AD violations**: Keep track of which molecules are unreliable

## Interpretation Guidelines

**R² Score:**
- > 0.9: Excellent
- 0.7-0.9: Good
- 0.5-0.7: Acceptable
- < 0.5: Poor (needs improvement)

**CCC:**
- > 0.95: Excellent agreement
- 0.85-0.95: Good agreement
- 0.75-0.85: Moderate agreement
- < 0.75: Poor agreement

**Overfitting Detection:**
- R²_train - R²_test < 0.1: Good generalization
- R²_train - R²_test 0.1-0.2: Mild overfitting
- R²_train - R²_test > 0.2: Significant overfitting

**Applicability Domain:**
- < 5% OOD: Excellent coverage
- 5-10% OOD: Good coverage
- 10-20% OOD: Acceptable
- > 20% OOD: Poor coverage (test set very different from training)

## Integration with Model Reporting

```python
from pharmatoxai.evaluation import (
    evaluate_model,
    scale_train_test,
    calibrate_ad_thresholds,
    applicability_domain_flags
)

def generate_model_report(model, X_train, y_train, X_test, y_test):
    """Generate comprehensive model evaluation report."""
    
    # 1. Training performance
    train_metrics = evaluate_model(model, X_train, y_train)
    
    # 2. Test performance
    test_metrics = evaluate_model(model, X_test, y_test)
    
    # 3. Applicability domain
    Z_train, Z_test, scaler = scale_train_test(X_train, X_test)
    thresholds = calibrate_ad_thresholds(Z_train)
    ad_flags = applicability_domain_flags(Z_train, Z_test, thresholds)
    ad_flags['OOD'] = (ad_flags[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1) >= 2)
    
    # 4. Performance on reliable predictions
    reliable_mask = ~ad_flags['OOD']
    reliable_metrics = evaluate_model(
        model,
        X_test[reliable_mask],
        y_test[reliable_mask]
    )
    
    # 5. Generate report
    report = f"""
QSAR Model Evaluation Report
{'='*60}

TRAINING PERFORMANCE:
  R² = {train_metrics['R2']:.3f}
  RMSE = {train_metrics['RMSE']:.3f}
  MAE = {train_metrics['MAE']:.3f}
  CCC = {train_metrics['CCC']:.3f}

TEST PERFORMANCE (All predictions):
  R² = {test_metrics['R2']:.3f}
  RMSE = {test_metrics['RMSE']:.3f}
  MAE = {test_metrics['MAE']:.3f}
  CCC = {test_metrics['CCC']:.3f}
  
OVERFITTING ANALYSIS:
  ΔR² (train-test) = {train_metrics['R2'] - test_metrics['R2']:.3f}
  Status: {'Good' if abs(train_metrics['R2'] - test_metrics['R2']) < 0.1 else 'Overfitting detected'}

APPLICABILITY DOMAIN:
  Total test molecules: {len(ad_flags)}
  Within domain: {reliable_mask.sum()} ({reliable_mask.sum()/len(ad_flags)*100:.1f}%)
  Out of domain: {(~reliable_mask).sum()} ({(~reliable_mask).sum()/len(ad_flags)*100:.1f}%)
  T² violations: {ad_flags['T2_flag'].sum()}
  MD² violations: {ad_flags['MD2_flag'].sum()}
  kNN violations: {ad_flags['kNN_flag'].sum()}

TEST PERFORMANCE (Within AD only):
  R² = {reliable_metrics['R2']:.3f}
  RMSE = {reliable_metrics['RMSE']:.3f}
  MAE = {reliable_metrics['MAE']:.3f}
  CCC = {reliable_metrics['CCC']:.3f}

OECD QSAR COMPLIANCE:
  {'✓' if test_metrics['R2'] > 0.6 else '✗'} R² > 0.6
  {'✓' if test_metrics['CCC'] > 0.85 else '✗'} CCC > 0.85
  {'✓' if abs(train_metrics['R2'] - test_metrics['R2']) < 0.2 else '✗'} Limited overfitting
  ✓ AD defined and assessed
"""
    
    return report

# Use in workflow
report = generate_model_report(model, X_train, y_train, X_test, y_test)
print(report)
```

## Common Issues and Solutions

**Issue**: All test molecules flagged as out-of-domain
- **Solution**: Training and test sets are too different, use more representative training data, lower α threshold, check for scaling issues

**Issue**: No molecules flagged but predictions are poor
- **Solution**: AD thresholds too permissive, increase α (e.g., 0.99), use stricter criteria (require only 1 violation instead of 2)

**Issue**: CCC much lower than R²
- **Solution**: Systematic bias in predictions, check for target transformation issues, consider recalibration

**Issue**: High RMSE but acceptable R²
- **Solution**: Large outlier errors, check for outliers in test set, consider robust metrics (MAE), apply AD filtering

**Issue**: AD methods disagree strongly
- **Solution**: Feature space is complex, consider using majority vote (2/3 methods), visualize in PCA space to understand violations
