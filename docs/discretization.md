# Discretization Module

## Overview

The `discretization` module provides tools for converting continuous pharmacokinetic and ADMET endpoints into categorical bins. It supports binary classification, multiclass categorization, and quantile-based binning strategies. This is essential when continuous measurements need to be converted to classification targets for categorical modeling.

## Theory

**Why Discretize Continuous Values?**

Discretization converts continuous variables into categorical classes. In QSAR/ADMET, this is useful when:

1. **Clinical decision boundaries exist**: Drugs are classified as "high clearance" vs "low clearance" based on clinical thresholds
2. **Regulatory classifications**: FDA/EMA use categorical risk classes
3. **Limited precision**: Measurements may not be precise enough to justify continuous modeling
4. **Classification models needed**: Some applications require yes/no decisions
5. **Simplifies interpretation**: Classes are easier to communicate than continuous values

**When NOT to Discretize:**

- Loss of information: Binning continuous values discards variation within bins
- Arbitrary thresholds: Decision boundaries may not be scientifically justified
- Reduced statistical power: Fewer distinct values means less information
- Model performance: Continuous models often perform better when data permits

**Discretization Strategies:**

1. **Binary (Threshold-based)**:
   - Splits data at a single cutoff point
   - Creates two classes: "Low" vs "High", "Safe" vs "Toxic"
   - Example: Clearance < 30 mL/min/kg (Low) vs ≥ 30 (High)
   - Use when: Clear clinical or regulatory threshold exists

2. **Multiclass (Multiple Thresholds)**:
   - Uses multiple boundaries to create 3+ classes
   - Creates ordinal classes: "Low", "Medium", "High"
   - Example: Half-life: < 6h (Short), 6-24h (Medium), > 24h (Long)
   - Use when: Multiple clinically relevant categories exist

3. **Quantile-based (Data-driven)**:
   - Splits data into equal-frequency bins based on distribution
   - Creates balanced classes
   - Example: Quartiles (4 bins with 25% of data each)
   - Use when: No known thresholds, exploratory analysis, balanced classes needed

**Pharmacokinetic Examples:**

- **Clearance**: High (>30 mL/min/kg) = rapid elimination
- **Half-life**: Long (>24h) = slow elimination, dosing implications
- **Volume of distribution**: High (>3 L/kg) = extensive tissue distribution
- **Bioavailability**: Low (<30%) = poor oral absorption
- **Protein binding**: High (>90%) = drug-drug interaction risk

## Main Functions

### `discretize_endpoint()`

Convert continuous values into categorical bins using binary, multiclass, or quantile strategies.

**Parameters:**
- `data` (array-like or pd.Series): Continuous values to discretize
- `strategy` (str): Discretization strategy. Options:
  - `'binary'`: Single threshold creates 2 classes
  - `'multiclass'`: Multiple thresholds create 3+ classes
  - `'quantile'`: Equal-frequency bins based on data distribution
  - Default: `'binary'`
- `thresholds` (list of float, optional): Strategy-dependent thresholds:
  - Binary: Single value `[threshold]`. Default: `[30]`
  - Multiclass: Multiple ordered values `[t1, t2, t3, ...]`. Required.
  - Quantile: Single integer `[n_bins]`. Default: `[4]` (quartiles)
  - **Note**: Default threshold of 30 is a conventional PK value. Always specify thresholds appropriate for your endpoint and units.
- `labels` (list of str, optional): Class names. Length must match number of classes. If None, uses integer labels (0, 1, 2, ...). Default: `None`

**Returns:**
- `array or pd.Series`: Discretized values (integers or labels). NaN values are preserved.

**Raises:**
- `ValueError`: If strategy is invalid, thresholds are missing/invalid, or labels length doesn't match classes

**Example:**
```python
from pharmatoxai.discretization import discretize_endpoint
import pandas as pd
import numpy as np

# Example: Clearance values in mL/min/kg
clearance = pd.Series([15, 28, 35, 52, 18, 42, np.nan, 61, 22])

# Binary classification (threshold at 30)
binary = discretize_endpoint(
    clearance,
    strategy='binary',
    thresholds=[30],
    labels=['Low', 'High']
)
print(binary)
# Output:
# 0     Low
# 1     Low
# 2    High
# 3    High
# 4     Low
# 5    High
# 6     NaN
# 7    High
# 8     Low

# Multiclass with custom boundaries
multiclass = discretize_endpoint(
    clearance,
    strategy='multiclass',
    thresholds=[20, 40],
    labels=['Low', 'Medium', 'High']
)
print(multiclass)
# Output:
# 0       Low
# 1    Medium
# 2    Medium
# 3      High
# 4       Low
# 5      High
# 6       NaN
# 7      High
# 8    Medium

# Quantile-based (3 equal-frequency bins)
quantile = discretize_endpoint(
    clearance,
    strategy='quantile',
    thresholds=[3]
)
print(quantile)
# Output:
# 0    0.0
# 1    1.0
# 2    1.0
# 3    2.0
# 4    0.0
# 5    2.0
# 6    NaN
# 7    2.0
# 8    0.0
```

## Common Use Cases

### Binary Classification for PK Parameters

```python
from pharmatoxai.discretization import discretize_endpoint
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
import pandas as pd

# Load dataset with continuous endpoint
df = load_data('pk_data.csv')
df = standard_smiles(df, smiles_col='SMILES')

# Clearance classification (FDA threshold: 30 mL/min/kg)
df['CL_class'] = discretize_endpoint(
    df['Clearance_mL_min_kg'],
    strategy='binary',
    thresholds=[30],
    labels=['Low_CL', 'High_CL']
)

# Half-life classification (24 hours = long)
df['T_half_class'] = discretize_endpoint(
    df['Half_life_hours'],
    strategy='binary',
    thresholds=[24],
    labels=['Short', 'Long']
)

# Bioavailability classification (30% = poor oral absorption)
df['F_class'] = discretize_endpoint(
    df['Bioavailability_%'],
    strategy='binary',
    thresholds=[30],
    labels=['Poor', 'Good']
)

print(df[['SMILES', 'Clearance_mL_min_kg', 'CL_class']].head())
```

### Multiclass Categorization

```python
from pharmatoxai.discretization import discretize_endpoint

# Volume of distribution classification (3 classes)
# Vd < 0.7 L/kg: Low (mainly plasma)
# 0.7-3 L/kg: Medium (distributed)
# > 3 L/kg: High (extensive tissue distribution)
df['Vd_class'] = discretize_endpoint(
    df['Volume_distribution_L_kg'],
    strategy='multiclass',
    thresholds=[0.7, 3.0],
    labels=['Low_Vd', 'Medium_Vd', 'High_Vd']
)

# Protein binding classification (3 classes)
# < 70%: Low binding
# 70-90%: Moderate binding
# > 90%: High binding (DDI risk)
df['PB_class'] = discretize_endpoint(
    df['Protein_binding_%'],
    strategy='multiclass',
    thresholds=[70, 90],
    labels=['Low_PB', 'Moderate_PB', 'High_PB']
)

# Half-life with 4 clinical categories
df['T_half_clinical'] = discretize_endpoint(
    df['Half_life_hours'],
    strategy='multiclass',
    thresholds=[6, 12, 24],
    labels=['Very_Short', 'Short', 'Medium', 'Long']
)

print(df[['SMILES', 'Protein_binding_%', 'PB_class']].head())
```

### Quantile-Based Binning for Exploratory Analysis

```python
from pharmatoxai.discretization import discretize_endpoint
import matplotlib.pyplot as plt

# Create quartiles (4 equal-frequency bins)
df['Activity_quartile'] = discretize_endpoint(
    df['IC50_nM'],
    strategy='quantile',
    thresholds=[4],
    labels=['Q1_Most_Potent', 'Q2', 'Q3', 'Q4_Least_Potent']
)

# Check distribution
print(df['Activity_quartile'].value_counts().sort_index())
# Output (approximately equal frequencies):
# Q1_Most_Potent    25
# Q2                25
# Q3                25
# Q4_Least_Potent   25

# Deciles for finer granularity
df['Activity_decile'] = discretize_endpoint(
    df['IC50_nM'],
    strategy='quantile',
    thresholds=[10]
)

# Visualize original vs discretized
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(df['IC50_nM'].dropna(), bins=30)
axes[0].set_xlabel('IC50 (nM)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Original Continuous Values')

df['Activity_quartile'].value_counts().sort_index().plot(kind='bar', ax=axes[1])
axes[1].set_xlabel('Quartile')
axes[1].set_ylabel('Count')
axes[1].set_title('Discretized into Quartiles')
plt.tight_layout()
plt.show()
```

### Integration with Classification Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.discretization import discretize_endpoint
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import stratified_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1. Load data with continuous endpoint
df = load_data('adme_data.csv')
df = standard_smiles(df, smiles_col='SMILES')

# 2. Discretize continuous endpoint
# Example: Permeability (Caco-2, 10^-6 cm/s)
# < 1: Poor permeability
# 1-10: Moderate permeability
# > 10: High permeability
df['Permeability_class'] = discretize_endpoint(
    df['Caco2_permeability'],
    strategy='multiclass',
    thresholds=[1.0, 10.0],
    labels=['Poor', 'Moderate', 'High']
)

print(f"Class distribution:")
print(df['Permeability_class'].value_counts())

# 3. Generate features
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# 4. Prepare data for classification
X = df_feat.filter(like='MorganFP_')
y = df_feat['Permeability_class']

# Remove NaN targets
mask = y.notna()
X, y = X[mask], y[mask]

# 5. Split data (stratified to preserve class balance)
train_idx, test_idx, _, _ = stratified_split(
    df_feat[mask],
    target_col='Permeability_class',
    test_size=0.2
)
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# 6. Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 7. Evaluate
y_pred = clf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
```

### Handling Edge Cases

```python
from pharmatoxai.discretization import discretize_endpoint
import pandas as pd
import numpy as np

# Data with missing values
data = pd.Series([10, 25, np.nan, 35, 50, np.nan, 75])

# NaN values are preserved
discretized = discretize_endpoint(
    data,
    strategy='binary',
    thresholds=[30],
    labels=['Low', 'High']
)
print(discretized)
# Output:
# 0     Low
# 1     Low
# 2     NaN
# 3    High
# 4    High
# 5     NaN
# 6    High

# Check for NaN
print(f"Missing values: {discretized.isna().sum()}")

# Handle quantile binning with few unique values
small_data = pd.Series([1, 1, 1, 2, 2, 3])

try:
    result = discretize_endpoint(
        small_data,
        strategy='quantile',
        thresholds=[5]  # Too many bins for unique values
    )
except ValueError as e:
    print(f"Error: {e}")
    # Solution: Use fewer bins
    result = discretize_endpoint(
        small_data,
        strategy='quantile',
        thresholds=[2]  # Reduced to 2 bins
    )
    print(result)
```

### Custom Thresholds from Literature

```python
from pharmatoxai.discretization import discretize_endpoint

# Literature-based thresholds for drug-like properties
df = load_data('compounds.csv')
df = standard_smiles(df, smiles_col='SMILES')

# Lipinski Rule of Five categories
# LogP: < 0 (hydrophilic), 0-3 (balanced), 3-5 (lipophilic), > 5 (very lipophilic)
df['LogP_class'] = discretize_endpoint(
    df['LogP'],
    strategy='multiclass',
    thresholds=[0, 3, 5],
    labels=['Hydrophilic', 'Balanced', 'Lipophilic', 'Very_Lipophilic']
)

# Molecular weight: < 200 (small), 200-500 (drug-like), > 500 (large)
df['MW_class'] = discretize_endpoint(
    df['MolWeight'],
    strategy='multiclass',
    thresholds=[200, 500],
    labels=['Small', 'Drug-like', 'Large']
)

# HBA: ≤ 10 (acceptable), > 10 (poor oral bioavailability)
df['HBA_class'] = discretize_endpoint(
    df['NumHAcceptors'],
    strategy='binary',
    thresholds=[10],
    labels=['Acceptable', 'High']
)

# Check Lipinski-like classes
ro5_pass = (
    (df['LogP_class'].isin(['Hydrophilic', 'Balanced', 'Lipophilic'])) &
    (df['MW_class'] == 'Drug-like') &
    (df['HBA_class'] == 'Acceptable')
)
print(f"Lipinski-compliant molecules: {ro5_pass.sum()}/{len(df)}")
```

## Best Practices

1. **Use domain knowledge for thresholds**: Base cutoffs on clinical, regulatory, or mechanistic understanding
2. **Document threshold rationale**: Always cite why specific thresholds were chosen
3. **Check class balance**: Ensure no class is too small (min ~10% of data)
4. **Preserve NaN**: Don't impute before discretization; discretization preserves missing values
5. **Avoid over-binning**: More bins ≠ better; typically 2-4 classes are sufficient
6. **Validate classes**: Check that classes correlate with biological outcomes
7. **Consider quantiles for exploration**: Use quantile strategy when no known thresholds exist
8. **Report continuous values too**: Discretization loses information; keep original values
9. **Stratify splits**: Use stratified splitting to preserve class balance in train/test
10. **Be consistent**: Apply same discretization to training, test, and validation sets

## Common Discretization Schemes

### PK Parameters

```python
# Clearance (mL/min/kg)
# Low: < 30, High: ≥ 30
df['CL_class'] = discretize_endpoint(df['CL'], 'binary', [30], ['Low', 'High'])

# Half-life (hours)
# Short: < 6, Medium: 6-24, Long: > 24
df['Thalf_class'] = discretize_endpoint(df['T_half'], 'multiclass', [6, 24], ['Short', 'Medium', 'Long'])

# Bioavailability (%)
# Poor: < 30, Moderate: 30-70, Good: > 70
df['F_class'] = discretize_endpoint(df['F_%'], 'multiclass', [30, 70], ['Poor', 'Moderate', 'Good'])

# Volume of distribution (L/kg)
# Low: < 0.7, Medium: 0.7-3, High: > 3
df['Vd_class'] = discretize_endpoint(df['Vd'], 'multiclass', [0.7, 3], ['Low', 'Medium', 'High'])
```

### Toxicity

```python
# LD50 (mg/kg)
# High toxicity: < 50, Moderate: 50-500, Low: > 500
df['Tox_class'] = discretize_endpoint(df['LD50'], 'multiclass', [50, 500], ['High', 'Moderate', 'Low'])

# IC50 (μM)
# Potent: < 1, Moderate: 1-10, Weak: > 10
df['Potency_class'] = discretize_endpoint(df['IC50_uM'], 'multiclass', [1, 10], ['Potent', 'Moderate', 'Weak'])
```

### ADME

```python
# Caco-2 Permeability (10^-6 cm/s)
# Poor: < 1, Moderate: 1-10, High: > 10
df['Perm_class'] = discretize_endpoint(df['Caco2'], 'multiclass', [1, 10], ['Poor', 'Moderate', 'High'])

# Plasma Protein Binding (%)
# Low: < 70, Moderate: 70-90, High: > 90
df['PPB_class'] = discretize_endpoint(df['PPB_%'], 'multiclass', [70, 90], ['Low', 'Moderate', 'High'])

# Solubility (log S)
# Poorly soluble: < -6, Moderately: -6 to -4, Soluble: > -4
df['Sol_class'] = discretize_endpoint(df['logS'], 'multiclass', [-6, -4], ['Poor', 'Moderate', 'Good'])
```

## Comparison of Strategies

```python
from pharmatoxai.discretization import discretize_endpoint
import pandas as pd

# Example data
data = pd.Series([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80])

# Binary: Simple threshold
binary = discretize_endpoint(data, 'binary', [40], ['Low', 'High'])
print("Binary:", binary.value_counts())
# Low     8
# High    7

# Multiclass: Multiple thresholds
multiclass = discretize_endpoint(data, 'multiclass', [30, 60], ['Low', 'Med', 'High'])
print("Multiclass:", multiclass.value_counts())
# Low     5
# Med     7
# High    3

# Quantile: Equal frequency
quantile = discretize_endpoint(data, 'quantile', [3], ['Q1', 'Q2', 'Q3'])
print("Quantile:", quantile.value_counts())
# Q1    5
# Q2    5
# Q3    5

# When to use each:
# - Binary: Clear clinical threshold (e.g., FDA cutoff)
# - Multiclass: Multiple known categories (e.g., risk levels)
# - Quantile: No known thresholds, exploratory modeling
```

## Integration with Model Persistence

```python
from pharmatoxai.discretization import discretize_endpoint
import pickle

# Save discretization parameters
discretization_config = {
    'strategy': 'multiclass',
    'thresholds': [1.0, 10.0],
    'labels': ['Poor', 'Moderate', 'High'],
    'endpoint': 'Permeability'
}

# Save configuration
with open('discretization_config.pkl', 'wb') as f:
    pickle.dump(discretization_config, f)

# Apply to new data
df_new = load_data('new_data.csv')

with open('discretization_config.pkl', 'rb') as f:
    config = pickle.load(f)

df_new['Permeability_class'] = discretize_endpoint(
    df_new[config['endpoint']],
    strategy=config['strategy'],
    thresholds=config['thresholds'],
    labels=config['labels']
)
```

## Common Issues and Solutions

**Issue**: All values in one class
- **Solution**: Check threshold appropriateness, examine data distribution, adjust thresholds based on data range

**Issue**: Too many classes with few samples
- **Solution**: Use fewer bins, combine similar classes, or collect more data

**Issue**: Quantile binning fails
- **Solution**: Too few unique values or too many bins requested, reduce number of bins or use multiclass with manual thresholds

**Issue**: Class imbalance after discretization
- **Solution**: Adjust thresholds to balance classes, use quantile strategy for balanced bins, or use class weights in modeling

**Issue**: Results differ from literature
- **Solution**: Check units (mg/kg vs μg/kg, hours vs minutes), verify threshold sources, confirm endpoint definitions match
