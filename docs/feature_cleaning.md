# Feature Cleaning Module

## Overview

The `feature_cleaning` module provides deterministic preprocessing utilities for molecular descriptors before machine learning. It handles missing values, removes low-variance and highly correlated features, and provides train/test-safe pipelines to prevent data leakage.

## Theory

**Why Feature Cleaning Matters**

Raw molecular descriptors often have problems:
- **NaN/Inf values**: Calculation failures or undefined properties
- **Low variance**: Constant or near-constant features add no information
- **High correlation**: Redundant features cause multicollinearity
- **Outliers**: Extreme values can destabilize models
- **Distribution shift**: Train/test feature distributions differ

**Principles:**

1. **No data leakage**: Statistics computed on training set only
2. **Deterministic**: No randomness except in outlier detection
3. **Explicit**: Each step is separate and documented
4. **Reproducible**: Same input always produces same output
5. **Conservative**: Remove only problematic features

**Feature Cleaning Order:**

1. Enforce numeric types
2. Replace infinities with NaN
3. Drop columns with excessive NaNs
4. Impute remaining NaNs (using train statistics only)
5. Remove low variance features
6. Remove highly correlated features
7. Optional: VIF-based multicollinearity removal
8. Optional: PCA dimensionality reduction

## Main Functions

### `clean_descriptors()`

Stateless descriptor cleaning for a single matrix.

**Use Case:** Quick cleaning when train/test split is not needed yet.

**Parameters:**
- `X` (pd.DataFrame): Input descriptor matrix
- `max_nan_frac` (float): Drop columns with NaN fraction above this. Default: `0.2`
- `var_threshold` (float): Drop columns with variance at or below this. Default: `0.0`
- `corr_threshold` (float): Drop one column from pairs with correlation above this. Default: `0.95`
- `vif_threshold` (float, optional): If provided, apply VIF-based pruning. Default: `None`

**Returns:**
- `pd.DataFrame`: Cleaned numeric DataFrame

**Example:**
```python
from pharmatoxai.feature_cleaning import clean_descriptors

# Basic cleaning
X_clean = clean_descriptors(
    X,
    max_nan_frac=0.2,
    var_threshold=0.01,
    corr_threshold=0.95
)

print(f"Features: {X.shape[1]} → {X_clean.shape[1]}")

# With VIF pruning (slow but thorough)
X_clean = clean_descriptors(
    X,
    max_nan_frac=0.2,
    var_threshold=0.01,
    corr_threshold=0.95,
    vif_threshold=10.0
)
```

### `remove_nan_inf()`

Replace infinities with NaN and drop columns exceeding max NaN fraction.

**Parameters:**
- `X` (pd.DataFrame): Input DataFrame
- `max_nan_frac` (float): Maximum allowed NaN fraction per column. Default: `0.2`

**Returns:**
- `pd.DataFrame`: DataFrame with problematic columns removed

**Example:**
```python
from pharmatoxai.feature_cleaning import remove_nan_inf

# Remove columns with >20% NaN/Inf
X_clean = remove_nan_inf(X, max_nan_frac=0.2)

# Stricter: remove columns with >5% NaN/Inf
X_clean = remove_nan_inf(X, max_nan_frac=0.05)
```

### `impute_median_train()`

Median imputation using train set only (prevents data leakage).

**Theory:**
Compute medians from training data only, then apply to both train and test. This ensures test set information doesn't leak into training.

**Parameters:**
- `X_train` (pd.DataFrame): Training data
- `X_other` (pd.DataFrame, optional): Test or validation data

**Returns:**
- `Tuple[pd.DataFrame, Optional[pd.DataFrame]]`: Imputed train and test DataFrames

**Example:**
```python
from pharmatoxai.feature_cleaning import impute_median_train

# Train/test safe imputation
X_train_imp, X_test_imp = impute_median_train(X_train, X_test)

# Train only
X_train_imp, _ = impute_median_train(X_train)
```

### `remove_low_variance()`

Remove columns with variance at or below threshold.

**Theory:**
Features with near-zero variance provide no discriminative information. Typical thresholds:
- 0.0: Only truly constant features
- 0.01: Near-constant features (99%+ same value)

**Parameters:**
- `X` (pd.DataFrame): Input DataFrame
- `threshold` (float): Variance threshold. Default: `0.0`

**Returns:**
- `pd.DataFrame`: DataFrame with low-variance columns removed

**Example:**
```python
from pharmatoxai.feature_cleaning import remove_low_variance

# Remove constant features
X_clean = remove_low_variance(X, threshold=0.0)

# Remove near-constant features
X_clean = remove_low_variance(X, threshold=0.01)
```

### `remove_correlated()`

Remove one column from each pair with correlation above threshold.

**Theory:**
Highly correlated features are redundant. When two features have correlation >threshold, keeps the first one encountered.

**Parameters:**
- `X` (pd.DataFrame): Input DataFrame
- `threshold` (float): Correlation threshold (absolute value). Default: `0.95`

**Returns:**
- `pd.DataFrame`: DataFrame with redundant columns removed

**Example:**
```python
from pharmatoxai.feature_cleaning import remove_correlated

# Remove highly correlated features
X_clean = remove_correlated(X, threshold=0.95)

# More aggressive pruning
X_clean = remove_correlated(X, threshold=0.85)

# Check what was removed
removed = set(X.columns) - set(X_clean.columns)
print(f"Removed {len(removed)} correlated features")
```

### `clean_vif()`

Iteratively remove features with VIF above threshold.

**Theory:**
Variance Inflation Factor (VIF) measures how much variance of a coefficient is inflated due to multicollinearity. VIF > 10 indicates problematic multicollinearity.

**Warning:** Computationally expensive for large feature sets. Use after variance and correlation filtering.

**Parameters:**
- `X` (pd.DataFrame): Input DataFrame
- `vif_threshold` (float): VIF threshold. Default: `10.0`

**Returns:**
- `pd.DataFrame`: DataFrame with high-VIF features removed

**Example:**
```python
from pharmatoxai.feature_cleaning import clean_vif

# Remove multicollinear features
X_clean = clean_vif(X, vif_threshold=10.0)

# More conservative
X_clean = clean_vif(X, vif_threshold=5.0)
```

### `DataCleaner` (Class)

Train/test-safe cleaning pipeline for QSAR datasets.

**Workflow:**
1. Initialize with column names to ignore
2. Load features from train/test DataFrames
3. Run cleaning pipeline
4. Extract cleaned train/test matrices

**Parameters:**
- `smiles_col` (str): SMILES column name. Default: `'smiles'`
- `target_col` (str): Target column name. Default: `'target'`
- `ignore_cols` (List[str], optional): Additional columns to ignore

**Methods:**
- `load_features(train_df, test_df)`: Extract and combine features
- `run_pipeline(...)`: Execute cleaning pipeline

**Example:**
```python
from pharmatoxai.feature_cleaning import DataCleaner

# Initialize
cleaner = DataCleaner(
    smiles_col='SMILES_clean',
    target_col='Activity',
    ignore_cols=['Scaffold', 'ID']
)

# Load features
df_features = cleaner.load_features(train_df, test_df)

# Run pipeline
df_clean, results = cleaner.run_pipeline(
    df_features,
    max_nan_frac=0.2,
    impute=True,
    variance=True,
    correlation=True,
    var_thresh=0.01,
    corr_thresh=0.95
)

# Extract cleaned data
X_train_clean = results['train_clean']
X_test_clean = results['test_clean']
feature_names = results['final_features']

print(f"Features: {len(feature_names)}")
```

### Advanced Functions

#### `remove_low_cardinality()`

Remove features with too few unique values.

**Parameters:**
- `train` (pd.DataFrame): Training data
- `test` (pd.DataFrame): Test data
- `min_unique` (int): Minimum unique values. Default: `5`
- `min_frac` (float): Minimum unique fraction. Default: `0.01`

**Returns:**
- `Tuple[pd.DataFrame, pd.DataFrame, dict]`: Cleaned train, test, and metadata

#### `remove_distribution_shift()`

Remove features with strong train/test distribution differences.

**Theory:**
Uses Kolmogorov-Smirnov test to detect distribution shift. High KS statistic indicates the feature has different distributions in train vs test.

**Parameters:**
- `train` (pd.DataFrame): Training data
- `test` (pd.DataFrame): Test data
- `ks_threshold` (float): KS statistic threshold. Default: `0.3`
- `min_samples` (int): Minimum samples for test. Default: `20`

**Returns:**
- `Tuple[pd.DataFrame, pd.DataFrame, dict]`

#### `remove_low_signal_regression()`

Remove features with weak univariate correlation with target.

**Theory:**
Uses Spearman correlation to measure monotonic relationship. Features with |ρ| < threshold have minimal predictive signal alone.

**Parameters:**
- `train` (pd.DataFrame): Training features
- `test` (pd.DataFrame): Test features
- `y_train` (pd.Series): Training target
- `min_abs_spearman` (float): Minimum absolute Spearman ρ. Default: `0.05`

**Returns:**
- `Tuple[pd.DataFrame, pd.DataFrame, dict]`

#### `remove_multicollinearity_pca()`

Reduce multicollinearity via PCA.

**Parameters:**
- `X` (pd.DataFrame): Input features
- `var_retained` (float): Fraction of variance to retain. Default: `0.95`

**Returns:**
- `pd.DataFrame`: PCA-transformed features

## Common Use Cases

### Basic Single-Matrix Cleaning

```python
from pharmatoxai.feature_cleaning import clean_descriptors

# Load descriptors
X = df_features[descriptor_cols]

# Clean
X_clean = clean_descriptors(
    X,
    max_nan_frac=0.2,
    var_threshold=0.01,
    corr_threshold=0.95
)

print(f"Cleaned: {X.shape[1]} → {X_clean.shape[1]} features")
```

### Train/Test Safe Cleaning

```python
from pharmatoxai.feature_cleaning import (
    remove_nan_inf,
    impute_median_train,
    remove_low_variance,
    remove_correlated
)

# 1. Remove bad columns (train-based)
X_train_clean = remove_nan_inf(X_train, max_nan_frac=0.2)
X_test_clean = X_test[X_train_clean.columns]

# 2. Impute (train statistics only)
X_train_clean, X_test_clean = impute_median_train(
    X_train_clean,
    X_test_clean
)

# 3. Variance filter (train-based)
keep_cols = remove_low_variance(X_train_clean, threshold=0.01).columns
X_train_clean = X_train_clean[keep_cols]
X_test_clean = X_test_clean[keep_cols]

# 4. Correlation filter (train-based)
keep_cols = remove_correlated(X_train_clean, threshold=0.95).columns
X_train_clean = X_train_clean[keep_cols]
X_test_clean = X_test_clean[keep_cols]

print(f"Final features: {X_train_clean.shape[1]}")
```

### Using DataCleaner Class

```python
from pharmatoxai.feature_cleaning import DataCleaner

# Initialize
cleaner = DataCleaner(
    smiles_col='SMILES_clean',
    target_col='Activity'
)

# Load features
df_features = cleaner.load_features(train_df, test_df)

# Run comprehensive pipeline
df_clean, results = cleaner.run_pipeline(
    df_features,
    max_nan_frac=0.2,
    impute=True,
    variance=True,
    correlation=True,
    outliers=False,
    var_thresh=0.01,
    corr_thresh=0.95
)

# Extract results
X_train_clean = results['train_clean']
X_test_clean = results['test_clean']
feature_names = results['final_features']

# Check cleaning summary
print(f"Initial features: {len(results['feature_cols_initial'])}")
print(f"After NaN/Inf: {len(results['after_naninf_features'])}")
print(f"Final features: {len(results['final_features'])}")
```

### Complete Workflow with Featurization

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import calculate_descriptors_dataframe
from pharmatoxai.splitting import stratified_split
from pharmatoxai.feature_cleaning import DataCleaner

# 1. Load and curate
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')

# 2. Generate descriptors
df_features = calculate_descriptors_dataframe(
    df,
    smiles_col='SMILES_clean',
    use_all_rdkit_descriptors=True
)

# 3. Split
train_idx, test_idx, train_df, test_df = stratified_split(
    df_features,
    target_col='Activity'
)

# 4. Clean features
cleaner = DataCleaner(
    smiles_col='SMILES_clean',
    target_col='Activity'
)
df_features = cleaner.load_features(train_df, test_df)
df_clean, results = cleaner.run_pipeline(
    df_features,
    max_nan_frac=0.2,
    impute=True,
    variance=True,
    correlation=True,
    var_thresh=0.01,
    corr_thresh=0.95
)

# 5. Extract for modeling
X_train = results['train_clean'].values
X_test = results['test_clean'].values
y_train = train_df['Activity'].values
y_test = test_df['Activity'].values

print(f"Ready for training: {X_train.shape}")
```

### Handling Mordred Descriptors

```python
from pharmatoxai.featurization import calculate_mordred_dataframe
from pharmatoxai.feature_cleaning import clean_descriptors

# Mordred produces many descriptors with NaN
df_mordred = calculate_mordred_dataframe(
    df,
    smiles_col='SMILES_clean'
)

# Aggressive cleaning for Mordred
descriptor_cols = [c for c in df_mordred.columns if c not in df.columns]
X = df_mordred[descriptor_cols]

X_clean = clean_descriptors(
    X,
    max_nan_frac=0.1,  # Stricter NaN threshold
    var_threshold=0.01,
    corr_threshold=0.90,  # More aggressive correlation pruning
    vif_threshold=10.0  # Optional: remove multicollinearity
)

print(f"Mordred: {X.shape[1]} → {X_clean.shape[1]} features")
```

## Best Practices

1. **Always clean after featurization**: Raw descriptors often have problems
2. **Use train/test-safe methods**: Prevents data leakage
3. **Start with basic cleaning**: NaN/Inf, variance, correlation
4. **Use VIF sparingly**: Computationally expensive, diminishing returns
5. **Document thresholds**: Record cleaning parameters for reproducibility
6. **Check feature reduction**: Too aggressive cleaning may hurt performance
7. **Validate distributions**: Ensure train/test features remain comparable
8. **Keep target separate**: Never include target in cleaning operations

## Choosing Thresholds

**max_nan_frac:**
- 0.2 (default): Balanced, removes features missing in >20% of molecules
- 0.1: Stricter, for high-quality datasets
- 0.5: Lenient, for datasets with many edge cases

**var_threshold:**
- 0.0: Remove only truly constant features
- 0.01: Remove near-constant features (recommended)
- 0.1: Aggressive, may remove useful features

**corr_threshold:**
- 0.95 (default): Removes near-perfect correlations
- 0.90: More aggressive, reduces redundancy
- 0.85: Very aggressive, use with caution

**vif_threshold:**
- 10.0 (default): Standard threshold for problematic multicollinearity
- 5.0: Conservative, for linear models
- 20.0: Lenient, for tree-based models

## Integration with Workflow

Complete QSAR pipeline with feature cleaning:

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import calculate_descriptors_dataframe
from pharmatoxai.splitting import scaffold_stratified_split
from pharmatoxai.feature_cleaning import DataCleaner
from pharmatoxai.training import train_model
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import Chem

# 1. Load and curate
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')

# 2. Add scaffolds
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else None

df['Scaffold'] = df['SMILES_clean'].apply(get_scaffold)

# 3. Generate descriptors
df_features = calculate_descriptors_dataframe(
    df,
    smiles_col='SMILES_clean',
    use_all_rdkit_descriptors=True
)

# 4. Split
train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
    df_features,
    scaffold_col='Scaffold',
    target_col='Activity'
)

# 5. Clean features
cleaner = DataCleaner(
    smiles_col='SMILES_clean',
    target_col='Activity',
    ignore_cols=['Scaffold']
)
df_features = cleaner.load_features(train_df, test_df)
df_clean, results = cleaner.run_pipeline(
    df_features,
    max_nan_frac=0.2,
    impute=True,
    variance=True,
    correlation=True,
    var_thresh=0.01,
    corr_thresh=0.95
)

# 6. Prepare for training
X_train = results['train_clean'].values
X_test = results['test_clean'].values
y_train = train_df['Activity'].values
y_test = test_df['Activity'].values

# 7. Train
model = train_model(X_train, y_train, model_type='xgboost')

# 8. Evaluate
from sklearn.metrics import r2_score
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Test R²: {r2:.3f}")
print(f"Features used: {len(results['final_features'])}")
```

## Common Issues and Solutions

**Issue**: Too many features removed

**Solution**: Relax cleaning thresholds
```python
X_clean = clean_descriptors(
    X,
    max_nan_frac=0.3,  # More lenient
    var_threshold=0.0,  # Only constant
    corr_threshold=0.98  # Higher correlation allowed
)
```

**Issue**: Model performance drops after cleaning

**Solution**: Try less aggressive correlation threshold or skip VIF
```python
X_clean = clean_descriptors(
    X,
    corr_threshold=0.98,
    vif_threshold=None  # Skip VIF
)
```

**Issue**: Cleaning is too slow

**Solution**: Skip VIF for large feature sets
```python
# VIF is O(p^3), skip for p > 200
if X.shape[1] > 200:
    X_clean = clean_descriptors(X, vif_threshold=None)
else:
    X_clean = clean_descriptors(X, vif_threshold=10.0)
```

**Issue**: Features have different scales

**Solution**: Standardize after cleaning (outside this module)
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_clean)
X_test_scaled = scaler.transform(X_test_clean)
```

**Issue**: Train/test feature distributions differ

**Solution**: Use `remove_distribution_shift()`
```python
from pharmatoxai.feature_cleaning import remove_distribution_shift

X_train_clean, X_test_clean, info = remove_distribution_shift(
    X_train,
    X_test,
    ks_threshold=0.3
)
print(f"Removed {info['removed_shifted']} shifted features")
```
