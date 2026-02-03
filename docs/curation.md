# Curation Module

## Overview

The `curation` module provides tools for standardizing and cleaning molecular structures represented as SMILES strings. It uses RDKit to perform chemical standardization, salt stripping, tautomer canonicalization, and deduplication.

## Theory

**Why Chemical Curation Matters:**

SMILES strings from different sources can represent the same molecule in different ways. For example:
- `CCO` and `OCC` both represent ethanol
- Salts like `CCO.Cl` need to be cleaned to just `CCO`
- Tautomers (molecules that rapidly interconvert) should be represented consistently

Chemical curation ensures:
1. **Consistency**: Same molecule = same SMILES
2. **Validity**: Invalid structures are removed
3. **Standardization**: Charges, stereochemistry, and tautomers are handled uniformly
4. **Deduplication**: Repeated molecules are identified and merged

**Chemical Standardization Steps:**

1. **Fragment Selection**: Remove salts and counterions, keep the largest fragment
2. **Normalization**: Fix unusual valences and charges
3. **Reionization**: Apply standard charge rules
4. **Tautomer Canonicalization**: Select canonical tautomer form
5. **Stereochemistry**: Assign or remove stereochemistry as needed
6. **Validation**: Check chemical validity before export

## Main Functions

### `standard_smiles()`

Standardize and curate SMILES in a DataFrame with parallel processing.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame containing SMILES
- `smiles_col` (str): Name of the column containing SMILES strings. Default: `'SMILES'`
- `n_jobs` (int): Number of parallel workers. Use -1 for all CPU cores. Default: `-1`
- `chunksize` (int): Number of molecules per parallel chunk. Default: `1000`
- `deduplicate` (bool): If True, remove duplicate molecules. Default: `True`
- `deduplicate_method` (str): Method for aggregating duplicate target values. Options: `'median'`, `'mean'`, `'first'`, `'last'`, `'min'`, `'max'`, `'random'`. Default: `'median'`
- `target_col` (str, optional): Name of target column for deduplication aggregation
- `**kwargs`: Additional parameters passed to `PharmaToxCurator`:
  - `keep_stereo` (bool): Preserve stereochemistry. Default: `True`
  - `remove_hs` (bool): Remove explicit hydrogens. Default: `True`
  - `tautomers` (bool): Perform tautomer canonicalization. Default: `True`
  - `neutral` (bool): Force neutralization (remove all charges). Default: `False`

**Returns:**
- `pd.DataFrame`: Curated DataFrame with new column `'SMILES_clean'` containing standardized SMILES

**Example:**
```python
from pharmatoxai.curation import standard_smiles
import pandas as pd

# Load data
df = pd.DataFrame({
    'SMILES': ['CCO.Cl', 'OCC', 'c1ccccc1', 'CC(=O)O'],
    'Activity': [1.5, 2.3, 3.1, 2.8]
})

# Standard curation with defaults
df_clean = standard_smiles(df, smiles_col='SMILES')
print(df_clean[['SMILES', 'SMILES_clean', 'Activity']])

# Curation without stereochemistry
df_clean = standard_smiles(df, keep_stereo=False)

# Curation with neutralization
df_clean = standard_smiles(df, neutral=True)

# Without deduplication
df_clean = standard_smiles(df, deduplicate=False)

# Custom deduplication (mean instead of median)
df_clean = standard_smiles(
    df,
    deduplicate=True,
    deduplicate_method='mean',
    target_col='Activity'
)
```

**Alias:** `stdsmi()` - Shorthand for `standard_smiles()`

### `deduplicate_smiles()`

Remove duplicate molecules based on chemical identity, with optional target aggregation.

**Theory:**
Chemical identity is determined by:
1. Selecting largest fragment
2. Removing all charges
3. Generating canonical SMILES

This ensures that molecules that differ only in salts, counterions, or charge states are recognized as duplicates.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `smiles_col` (str): Name of SMILES column. Default: `'SMILES'`
- `target_col` (str, optional): Name of target column for aggregation
- `method` (str): Aggregation method for duplicate targets. Default: `'median'`
- `random_state` (int): Random seed for `'random'` method. Default: `42`
- `max_target_std` (float, optional): Maximum allowed standard deviation in target values for duplicates. If exceeded, raises error

**Returns:**
- `pd.DataFrame`: Deduplicated DataFrame

**Example:**
```python
from pharmatoxai.curation import deduplicate_smiles

# Basic deduplication
df_unique = deduplicate_smiles(df, smiles_col='SMILES')

# With target aggregation (median)
df_unique = deduplicate_smiles(
    df,
    smiles_col='SMILES',
    target_col='Activity',
    method='median'
)

# Check for high variance in duplicates
df_unique = deduplicate_smiles(
    df,
    target_col='Activity',
    max_target_std=0.5  # Error if std > 0.5
)
```

### `remove_outliers()`

Remove outliers from the target variable using statistical methods.

**Methods:**
1. **IQR (Interquartile Range)**: Values outside [Q1 - threshold×IQR, Q3 + threshold×IQR]
2. **Z-score**: Absolute z-scores above threshold
3. **Modified Z-score**: Using Median Absolute Deviation (more robust)
4. **Percentile**: Remove extreme percentiles

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `target_col` (str): Name of target column
- `method` (str): Outlier detection method. Options: `'iqr'`, `'zscore'`, `'modified_zscore'`, `'percentile'`. Default: `'iqr'`
- `threshold` (float, optional): Method-specific threshold. If None, uses default:
  - IQR: 1.5
  - Z-score: 3.0
  - Modified Z-score: 3.5
  - Percentile: 1.0 (trim 1% from each tail)

**Returns:**
- `pd.DataFrame`: DataFrame with outlier rows removed

**Example:**
```python
from pharmatoxai.curation import remove_outliers

# Remove outliers using IQR method (default)
df_clean = remove_outliers(df, target_col='Activity')

# Using Z-score method with custom threshold
df_clean = remove_outliers(
    df,
    target_col='Activity',
    method='zscore',
    threshold=2.5
)

# Using modified Z-score (robust to outliers themselves)
df_clean = remove_outliers(
    df,
    target_col='LogP',
    method='modified_zscore'
)

# Using percentile method (remove top/bottom 2.5%)
df_clean = remove_outliers(
    df,
    target_col='IC50',
    method='percentile',
    threshold=2.5
)
```

### `PharmaToxCurator` (Class)

Low-level class for standardizing individual SMILES strings.

**Parameters:**
- `keep_stereo` (bool): Preserve stereochemistry. Default: `True`
- `remove_hs` (bool): Remove explicit hydrogens. Default: `True`
- `tautomers` (bool): Canonicalize tautomers. Default: `True`
- `neutral` (bool): Force neutralization. Default: `False`

**Methods:**
- `curate(smiles: str) -> Optional[str]`: Standardize a single SMILES string

**Example:**
```python
from pharmatoxai.curation import PharmaToxCurator

# Create curator
curator = PharmaToxCurator(keep_stereo=True, tautomers=True)

# Curate single SMILES
clean_smiles = curator.curate('CCO.Cl')
print(clean_smiles)  # 'CCO'

# Invalid SMILES returns None
result = curator.curate('INVALID')
print(result)  # None
```

## Common Use Cases

### Basic Curation Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles

# Load data
df = load_data('molecules.csv')
print(f"Original: {len(df)} molecules")

# Curate with defaults (keeps stereo, canonicalizes tautomers)
df_clean = standard_smiles(
    df,
    smiles_col='SMILES',
    deduplicate=True,
    target_col='Activity'
)
print(f"After curation: {len(df_clean)} unique valid molecules")
```

### Handling Duplicates with Different Strategies

```python
from pharmatoxai.curation import standard_smiles

# Use median for continuous values (default)
df_median = standard_smiles(
    df,
    deduplicate_method='median',
    target_col='pIC50'
)

# Use mean for normally distributed values
df_mean = standard_smiles(
    df,
    deduplicate_method='mean',
    target_col='LogP'
)

# Keep first occurrence (no aggregation)
df_first = standard_smiles(
    df,
    deduplicate_method='first',
    target_col='Activity'
)
```

### Cleaning Data with Outliers

```python
from pharmatoxai.curation import standard_smiles, remove_outliers

# 1. Standardize SMILES
df_clean = standard_smiles(df, smiles_col='SMILES')

# 2. Remove target outliers
df_clean = remove_outliers(
    df_clean,
    target_col='Activity',
    method='iqr',
    threshold=1.5
)

print(f"Final dataset: {len(df_clean)} molecules")
```

### Processing Large Datasets

```python
# Use all CPU cores for parallel processing
df_clean = standard_smiles(
    df,
    n_jobs=-1,       # Use all cores
    chunksize=5000   # Process 5000 molecules per chunk
)
```

## Best Practices

1. **Always curate before featurization**: Standardized SMILES ensure consistent descriptors
2. **Use deduplication**: Avoid data leakage from duplicated molecules
3. **Check for outliers**: Extreme values can skew model training
4. **Keep stereochemistry when relevant**: Important for chiral drugs
5. **Use tautomer canonicalization**: Ensures tautomers are represented consistently
6. **Inspect rejected molecules**: Check why molecules were filtered out

## Validation and Quality Checks

```python
from pharmatoxai.curation import standard_smiles

# Before curation
print(f"Before: {len(df)} molecules")
print(f"Unique SMILES: {df['SMILES'].nunique()}")

# After curation
df_clean = standard_smiles(df, smiles_col='SMILES')
print(f"After: {len(df_clean)} molecules")
print(f"Valid SMILES: {df_clean['SMILES_clean'].notna().sum()}")
print(f"Unique structures: {df_clean['SMILES_clean'].nunique()}")

# Check what was filtered
n_filtered = len(df) - len(df_clean)
print(f"Filtered: {n_filtered} molecules ({n_filtered/len(df)*100:.1f}%)")
```

## Integration with Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles, remove_outliers
from pharmatoxai.featurization import generate_fingerprints_dataframe

# Complete curation workflow
df = load_data('molecules.csv')

# Step 1: Standardize SMILES
df = standard_smiles(
    df,
    smiles_col='SMILES',
    deduplicate=True,
    target_col='Activity'
)

# Step 2: Remove outliers
df = remove_outliers(df, target_col='Activity', method='iqr')

# Step 3: Generate features
df_features = generate_fingerprints_dataframe(
    df,
    smiles_col='SMILES_clean'
)

print(f"Ready for modeling: {len(df_features)} molecules")
```

## Common Issues and Solutions

**Issue**: Too many molecules filtered out
- **Solution**: Check SMILES validity, reduce stringency (e.g., `neutral=False`)

**Issue**: High variance in duplicate values
- **Solution**: Investigate data quality, use `max_target_std` to catch problematic cases

**Issue**: Slow processing
- **Solution**: Increase `chunksize`, use more cores with `n_jobs=-1`

**Issue**: Stereochemistry lost
- **Solution**: Set `keep_stereo=True` in `standard_smiles()`
