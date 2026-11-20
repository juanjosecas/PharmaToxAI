# Splitting Module

## Overview

The `splitting` module provides train/test splitting strategies designed specifically for QSAR/QSPR modeling. It includes stratified splitting for regression, scaffold-based splitting to prevent data leakage, and combined scaffold-stratified methods.

## Theory

**Why Careful Splitting Matters in QSAR**

Standard random splitting can lead to **data leakage** in molecular datasets:
- Similar molecules often have similar properties
- Training on molecules structurally similar to test set inflates performance
- Models may not generalize to truly novel scaffolds

**Three Splitting Strategies:**

1. **Stratified Split**: Ensures target value distribution is balanced
   - Good for: General QSAR models
   - Pros: Balanced train/test distributions
   - Cons: May have structurally similar molecules in both sets

2. **Scaffold Split**: Separates molecules by Bemis-Murcko scaffold
   - Good for: Testing generalization to new scaffolds
   - Pros: Prevents scaffold leakage, realistic evaluation
   - Cons: Can create imbalanced distributions

3. **Scaffold-Stratified Split**: Combines both approaches
   - Good for: Best of both worlds
   - Pros: Balanced distributions + scaffold separation
   - Cons: More complex, may fail with small datasets

**Bemis-Murcko Scaffolds:**

The Bemis-Murcko scaffold is the core structure after removing side chains and decorations:
- `CCOc1ccccc1` → scaffold: `c1ccccc1` (benzene)
- `c1cc(N)ccc1C` → scaffold: `c1ccccc1` (benzene)

Molecules with the same scaffold are treated as a group and kept together in train or test.

**When to Use Each Method:**

- **Random**: Quick testing, small datasets
- **Stratified**: General QSAR with balanced target
- **Scaffold**: Prospective modeling, scaffold hopping, lead optimization
- **Scaffold-Stratified**: Production models requiring both properties

## Main Functions

### `stratified_split()`

Split with stratification over binned target values.

**Theory:**
Target values are binned into quantiles, then stratified splitting ensures each bin is proportionally represented in train and test sets.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `target_col` (str): Name of target column
- `test_size` (float): Fraction for test set. Default: `0.2`
- `n_bins` (int): Number of bins for target stratification. Default: `10`
- `random_state` (int): Random seed for reproducibility. Default: `42`

**Returns:**
- `train_idx` (pd.Index): Training set indices
- `test_idx` (pd.Index): Test set indices
- `train_df` (pd.DataFrame): Training set DataFrame
- `test_df` (pd.DataFrame): Test set DataFrame

**Example:**
```python
from pharmatoxai.splitting import stratified_split

# Basic stratified split
train_idx, test_idx, train_df, test_df = stratified_split(
    df,
    target_col='Activity',
    test_size=0.2
)

print(f"Train: {len(train_df)}, Test: {len(test_df)}")

# Custom binning
train_idx, test_idx, train_df, test_df = stratified_split(
    df,
    target_col='pIC50',
    test_size=0.15,
    n_bins=20,  # Finer binning
    random_state=123
)

# Verify distribution balance
import matplotlib.pyplot as plt
plt.hist(train_df['Activity'], alpha=0.5, label='Train', bins=20)
plt.hist(test_df['Activity'], alpha=0.5, label='Test', bins=20)
plt.legend()
plt.show()
```

### `scaffold_split()`

Split by Bemis-Murcko scaffolds to prevent data leakage.

**Theory:**
Each unique scaffold is treated as an atomic unit—all molecules with the same scaffold go to either train or test. This prevents the model from learning scaffold-specific patterns that wouldn't generalize to novel scaffolds.

**Algorithm:**
1. Group molecules by scaffold
2. Shuffle scaffolds (reproducibly)
3. Sort by scaffold size (largest first)
4. Greedily assign scaffolds to train until target size reached
5. Remaining scaffolds go to test

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `scaffold_col` (str): Name of column containing precomputed scaffolds
- `test_size` (float): Fraction for test set. Default: `0.2`
- `random_state` (int): Random seed. Default: `42`

**Returns:**
- `train_idx`, `test_idx`, `train_df`, `test_df`

**Important:**
- Supply `scaffold_col` with precomputed Bemis–Murcko SMILES.
- If that column contains null/empty scaffolds, supply `smiles_col` as well.
  Valid cyclic compounds with missing scaffolds are recovered from SMILES.
- Ringless molecules genuinely have empty Bemis–Murcko scaffolds. They are
  retained and grouped into connected components using radius-2 Morgan
  fingerprint Tanimoto similarity (default threshold 0.8). Any pair exceeding
  the threshold must remain in the same partition. This is a **methodological
  choice**, not a specific OECD/ICH rule.
- The acyclic similarity grouping takes O(n²) comparisons in the number of
  ringless molecules; connected components may become large through transitive
  links. If all compounds belong to one group, a valid scaffold split is
  impossible and the function raises an error.
- Missing/invalid SMILES for unresolved scaffolds produce an explicit error.
  The function never silently drops molecules.
- Test size is approximate because a chemical group cannot be divided.
- A scaffold-disjoint partition is not a substitute for applicability-domain
  assessment or an independent external evaluation. OECD/ICH do not prescribe
  this specific split algorithm.

**Example:**
```python
from pharmatoxai.splitting import scaffold_split
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import Chem

# Precompute scaffolds
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

df['Scaffold'] = df['SMILES'].apply(get_scaffold)

# Scaffold split
train_idx, test_idx, train_df, test_df = scaffold_split(
    df,
    scaffold_col='Scaffold',
    smiles_col='SMILES',
    test_size=0.2
)

# Check scaffold overlap (should be zero)
from pharmatoxai.splitting import scaffold_group_keys
groups = scaffold_group_keys(df, 'Scaffold', smiles_col='SMILES')
overlap = set(groups.loc[train_idx]) & set(groups.loc[test_idx])
print(f"Chemical grouping overlap: {len(overlap)}")  # 0
```

### `random_split()`

Simple random train/test split.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `test_size` (float): Fraction for test set. Default: `0.2`
- `random_state` (int): Random seed. Default: `42`

**Returns:**
- `train_idx`, `test_idx`, `train_df`, `test_df`

**Example:**
```python
from pharmatoxai.splitting import random_split

train_idx, test_idx, train_df, test_df = random_split(
    df,
    test_size=0.2,
    random_state=42
)
```

### `scaffold_stratified_split()`

Combine scaffold splitting with stratification (for regression).

**Theory:**
1. Compute summary statistic (median/mean) of target per scaffold
2. Bin scaffolds by their summary statistic
3. Stratified split at scaffold level
4. Assign all molecules from each scaffold to train or test

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `scaffold_col` (str): Name of scaffold column
- `target_col` (str): Name of target column
- `test_size` (float): Fraction for test set. Default: `0.2`
- `n_bins` (int): Number of bins for stratification. Default: `10`
- `random_state` (int): Random seed. Default: `42`
- `agg` (str): Aggregation method (`'median'` or `'mean'`). Default: `'median'`

**Returns:**
- `train_idx`, `test_idx`, `train_df`, `test_df`

**Example:**
```python
from pharmatoxai.splitting import scaffold_stratified_split

# Scaffold-aware stratified split
train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
    df,
    scaffold_col='Scaffold',
    target_col='Activity',
    test_size=0.2,
    n_bins=10,
    agg='median'
)

# Verify: no scaffold overlap + balanced distribution
train_scaffolds = set(train_df['Scaffold'])
test_scaffolds = set(test_df['Scaffold'])
print(f"Scaffold overlap: {len(train_scaffolds & test_scaffolds)}")

import matplotlib.pyplot as plt
plt.hist(train_df['Activity'], alpha=0.5, label='Train', bins=20)
plt.hist(test_df['Activity'], alpha=0.5, label='Test', bins=20)
plt.legend()
plt.show()
```

### `scaffold_stratified_classification_split()`

Scaffold-aware stratified split for classification.

**Theory:**
Uses majority class per scaffold for stratification instead of target summary statistics.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `scaffold_col` (str): Name of scaffold column
- `target_col` (str): Name of target column (class labels)
- `test_size` (float): Fraction for test set. Default: `0.2`
- `random_state` (int): Random seed. Default: `42`

**Returns:**
- `train_idx`, `test_idx`, `train_df`, `test_df`

**Example:**
```python
from pharmatoxai.splitting import scaffold_stratified_classification_split

# For binary/multiclass classification
train_idx, test_idx, train_df, test_df = scaffold_stratified_classification_split(
    df,
    scaffold_col='Scaffold',
    target_col='Active',  # 0 or 1
    test_size=0.2
)
```

### `split_dataset()`

Unified dispatcher for all splitting methods.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `target_col` (str): Name of target column
- `scaffold_col` (str): Name of scaffold column (required for scaffold methods)
- `method` (str): Splitting method. Options: `'stratified'`, `'scaffold'`, `'scaffold_stratified'`, `'random'`. Default: `'stratified'`
- `test_size` (float): Fraction for test set. Default: `0.2`
- `n_bins` (int): Number of bins (for stratified methods). Default: `10`
- `random_state` (int): Random seed. Default: `42`
- `target_type` (str): Type of target (`'regression'` or `'classification'`). Default: `'regression'`

**Returns:**
- `train_idx`, `test_idx`, `train_df`, `test_df`

**Example:**
```python
from pharmatoxai.splitting import split_dataset

# Easy switching between methods
train_idx, test_idx, train_df, test_df = split_dataset(
    df,
    target_col='Activity',
    scaffold_col='Scaffold',
    method='scaffold_stratified',
    target_type='regression',
    test_size=0.2
)
```

## Common Use Cases

### Basic Stratified Split for QSAR

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.splitting import stratified_split

# Load and prepare data
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')

# Stratified split
train_idx, test_idx, train_df, test_df = stratified_split(
    df,
    target_col='Activity',
    test_size=0.2
)

print(f"Train: {len(train_df)}, Test: {len(test_df)}")
```

### Scaffold Split for Lead Optimization

```python
from pharmatoxai.splitting import scaffold_split
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import Chem

# Generate scaffolds
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

df['Scaffold'] = df['SMILES_clean'].apply(get_scaffold)
df = df.dropna(subset=['Scaffold'])

# Scaffold-based split
train_idx, test_idx, train_df, test_df = scaffold_split(
    df,
    scaffold_col='Scaffold',
    test_size=0.2
)

# Verify no scaffold leakage
from pharmatoxai.splitting import scaffold_overlap

metrics = scaffold_overlap(train_df, test_df, mol_col='SMILES_clean')
print(f"Scaffold overlap: {metrics['percent_test_leaked']:.1f}%")
```

### Best Practice: Scaffold-Stratified Split

```python
from pharmatoxai.splitting import scaffold_stratified_split

# Precompute scaffolds
df['Scaffold'] = df['SMILES_clean'].apply(get_scaffold)
df = df.dropna(subset=['Scaffold'])

# Combined approach
train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
    df,
    scaffold_col='Scaffold',
    target_col='pIC50',
    test_size=0.2,
    n_bins=10,
    agg='median'
)

# Verify both criteria
print(f"Train: {len(train_df)}, Test: {len(test_df)}")
print(f"Train mean: {train_df['pIC50'].mean():.2f}")
print(f"Test mean: {test_df['pIC50'].mean():.2f}")
```

### Complete Workflow with Feature Splitting

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import scaffold_stratified_split
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import Chem

# 1. Load and curate
df = load_data('molecules.csv')
df = standard_smiles(df)

# 2. Generate scaffolds
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else None

df['Scaffold'] = df['SMILES_clean'].apply(get_scaffold)
df = df.dropna(subset=['Scaffold'])

# 3. Generate features
df_features = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# 4. Split
train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
    df_features,
    scaffold_col='Scaffold',
    target_col='Activity',
    test_size=0.2
)

# 5. Separate features and target
feature_cols = [c for c in train_df.columns if c.startswith('MorganFP_')]
X_train = train_df[feature_cols]
y_train = train_df['Activity']
X_test = test_df[feature_cols]
y_test = test_df['Activity']

print(f"Ready for training: X_train {X_train.shape}, X_test {X_test.shape}")
```

### Cross-Validation with Scaffold Awareness

```python
from sklearn.model_selection import GroupKFold
import numpy as np

# Use scaffolds as groups for CV
gkf = GroupKFold(n_splits=5)

for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=df['Scaffold'])):
    X_train_fold = X.iloc[train_idx]
    X_val_fold = X.iloc[val_idx]
    y_train_fold = y.iloc[train_idx]
    y_val_fold = y.iloc[val_idx]
    
    # Train and evaluate
    print(f"Fold {fold+1}: Train={len(train_idx)}, Val={len(val_idx)}")
```

### Evaluating Split Quality

```python
from pharmatoxai.splitting import (
    scaffold_split,
    scaffold_overlap,
    tanimoto_distance
)

# Perform split
train_idx, test_idx, train_df, test_df = scaffold_split(
    df,
    scaffold_col='Scaffold',
    test_size=0.2
)

# 1. Check scaffold overlap
metrics = scaffold_overlap(train_df, test_df, mol_col='mol')
print(f"Scaffolds - Train: {metrics['n_scaffolds_train']}, Test: {metrics['n_scaffolds_test']}")
print(f"Overlap: {metrics['n_overlap']} ({metrics['percent_test_leaked']:.1f}%)")

# 2. Check structural similarity
distances = tanimoto_distance(train_df, test_df, mol_col='mol')
print(f"Tanimoto distance - Mean: {distances.mean():.3f}, Min: {distances.min():.3f}")
```

## Best Practices

1. **Always use scaffold split for final evaluation**: Tests true generalization
2. **Use stratified split for model development**: Faster iterations, balanced sets
3. **Precompute scaffolds once**: Store in DataFrame for efficiency
4. **Verify split quality**: Check scaffold overlap and target distribution
5. **Use consistent random_state**: Ensures reproducibility
6. **Handle small datasets carefully**: May need simpler splitting strategies
7. **Consider time splits for temporal data**: If molecules collected over time
8. **Use scaffold-stratified for production**: Best balance of requirements

## When to Use Each Method

**Random Split:**
- Quick experiments
- Very small datasets (<100 molecules)
- Internally diverse datasets

**Stratified Split:**
- Balanced target distribution needed
- Development and hyperparameter tuning
- Imbalanced regression tasks

**Scaffold Split:**
- Final model evaluation
- Testing scaffold hopping ability
- Prospective prediction scenarios
- Lead optimization campaigns

**Scaffold-Stratified Split:**
- Production models
- Large datasets (>1000 molecules)
- When both balance and generalization matter

## Integration with Workflow

Complete QSAR modeling workflow:

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import scaffold_stratified_split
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
df = df.dropna(subset=['Scaffold'])

# 3. Generate features
df_features = generate_fingerprints_dataframe(
    df,
    smiles_col='SMILES_clean'
)

# 4. Scaffold-aware split
train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
    df_features,
    scaffold_col='Scaffold',
    target_col='Activity',
    test_size=0.2
)

# 5. Prepare for training
feature_cols = [c for c in train_df.columns if c.startswith('MorganFP_')]
X_train = train_df[feature_cols].values
y_train = train_df['Activity'].values
X_test = test_df[feature_cols].values
y_test = test_df['Activity'].values

# 6. Train model
model = train_model(X_train, y_train, model_type='xgboost')

# 7. Evaluate
from sklearn.metrics import r2_score
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Test R²: {r2:.3f}")
```

## Common Issues and Solutions

**Issue**: Scaffold split creates very imbalanced train/test

**Solution**: Use scaffold-stratified split or adjust test_size
```python
train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
    df,
    scaffold_col='Scaffold',
    target_col='Activity',
    test_size=0.15  # Adjust size
)
```

**Issue**: Too few scaffolds for stratification

**Solution**: Reduce n_bins or use simple scaffold split
```python
train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
    df,
    scaffold_col='Scaffold',
    target_col='Activity',
    n_bins=5  # Fewer bins
)
```

**Issue**: Scaffold column has missing values

**Solution**: Generate scaffolds properly or filter before split
```python
df['Scaffold'] = df['SMILES_clean'].apply(get_scaffold)
df = df.dropna(subset=['Scaffold'])  # Remove failures
```

**Issue**: Test performance much worse than train

**Solution**: Expected with scaffold split—indicates model relies on scaffold-specific patterns. Consider:
- More diverse training data
- Better feature engineering
- More generalizable model architecture
