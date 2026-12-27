# Featurization Module

## Overview

The `featurization` module provides tools for converting molecular structures (SMILES) into numerical features suitable for machine learning. It supports multiple types of molecular representations including fingerprints and physicochemical descriptors from RDKit, Mordred, and PaDEL.

## One entry point for all molecular feature generators

Use `generate_features()` when you want to combine several molecular
representations. The individual functions and previous wrappers are unchanged.

```python
from pharmatoxai import generate_features

X = generate_features(
    df,
    backends=["rdkit2d", "morgan", "chemberta"],
    smiles_col="SMILES",
    backend_options={
        "morgan": {"radius": 2, "n_bits": 1024},
        "chemberta": {"device": "cuda", "batch_size": 16, "canonicalize": True},
    },
)
```

The result contains numeric columns only, ready for the usual cleaning and ML
workflow. Use `include_input=True` to keep SMILES, endpoints and metadata alongside
the features (do not pass those extra columns to the estimator). A list, Series
or single SMILES is also accepted.

| Backend names | What they calculate |
| --- | --- |
| `rdkit2d`, `rdkit_full`, `rdkit_custom` | Curated, full and custom RDKit descriptors |
| `morgan`, `maccs`, `morgan_chiral` | RDKit fingerprints |
| `mordred`, `padel` | Molecular descriptor sets |
| `ecfp`, `fcfp`, `molfeat_maccs`, `molfeat_rdkit2d`, `pharmacophore_2d` | Molfeat fingerprint and descriptor blocks |
| `chemberta`, `transformer` | Hugging Face frozen embeddings; set `model_name` for compatible checkpoints |
| `molfeat_chemberta`, `graphormer` | Molfeat pretrained embeddings |
| `xtb`, `opera_pka`, `alerts` | Electronic, ionization and structural-alert features |
| `deepchem_graph`, `pyg_graph`, `nitrosamine` | Graphs or variable-length, site-specific records; blocks only |

For example, set `backend_options={"xtb": {"work_root": "xtb_runs", "gfn_level": 2}}`
or `backend_options={"opera_pka": {"opera_executable": "/path/to/OPERA"}}` when
selecting those installed external programs. See their individual documentation
for backend-specific parameters. OPERA may report missing values for molecules
that are not ionizable or for failed predictions; use the original pKa API for
diagnostics. Do not assume predictions are experimental measurements.

`output="blocks"` is useful for graph or token-level models, or to inspect
feature families separately:

```python
blocks = generate_features(
    ["CCO", "CC(=O)O", "c1ccccc1"],
    ["morgan", "transformer"],
    backend_options={"transformer": {"output": "tokens"}},
    output="blocks",
)
X_fp = blocks["morgan"]
tokens, mask = blocks["transformer"]
```

Columns have a backend prefix (e.g. `morgan__MorganFP_0`) to prevent ambiguity.
The input index and order are retained, including repeated labels. Invalid
SMILES, absent optional dependencies, and incomplete backend outputs raise an
error rather than silently dropping rows. Individual missing descriptor values
are not imputed. Some backends, especially xTB, can produce different descriptor
columns depending on which properties are available; check the training feature
schema at inference, and use the same backend options and model revision.
Keep scaling, imputation and feature selection inside the training pipeline.
Token embeddings and graphs are aligned positionally and are never flattened
implicitly. Optional dependencies and first-time model downloads are required
only for the requested backends.

## Theory

**Why Molecular Featurization?**

Machine learning models cannot work directly with molecular structures. Featurization transforms SMILES strings into numeric vectors that capture molecular properties and structural patterns.

**Fingerprints vs Descriptors:**

1. **Fingerprints** are binary vectors encoding structural fragments:
   - Each bit represents presence/absence of a specific substructure
   - Morgan (circular) fingerprints capture atom environments at different radii
   - MACCS keys encode 166 predefined pharmacophore features
   - Good for similarity searches and classification
   - Typically 1024-4096 bits

2. **Descriptors** are continuous physicochemical properties:
   - Molecular weight, LogP, TPSA, ring counts, etc.
   - Interpretable and chemically meaningful
   - Better for understanding structure-property relationships
   - RDKit provides ~200 descriptors, Mordred >1800

**Which to Use?**

- **Fingerprints**: Fast, good for classification, structural similarity
- **RDKit descriptors**: Balanced, interpretable, sufficient for most tasks
- **Mordred**: Comprehensive, slower, best for complex problems
- **Combined**: Often best performance, but requires careful cleaning

## Main Functions

### `generate_fingerprints_dataframe()`

Generate molecular fingerprints for all valid SMILES in a DataFrame.

**Supported Types:**
- `"morgan"`: Circular Morgan fingerprints (default)
- `"maccs"`: MACCS keys (166 predefined structural patterns)

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame containing SMILES
- `smiles_col` (str): Name of column containing SMILES strings. Default: `'SMILES'`
- `radius` (int): Radius for Morgan fingerprints. Default: `2`
- `n_bits` (int): Number of bits for Morgan fingerprints. Default: `2048`
- `type` (str): Fingerprint type (`'morgan'` or `'maccs'`). Default: `'morgan'`

**Returns:**
- `pd.DataFrame`: DataFrame with original columns plus fingerprint features

**Raises:**
- Invalid SMILES are silently dropped

**Example:**
```python
from pharmatoxai.featurization import generate_fingerprints_dataframe

# Morgan fingerprints (default: radius=2, 2048 bits)
df_fp = generate_fingerprints_dataframe(
    df,
    smiles_col='SMILES_clean',
    type='morgan'
)

# Custom Morgan settings
df_fp = generate_fingerprints_dataframe(
    df,
    smiles_col='SMILES_clean',
    radius=3,
    n_bits=4096,
    type='morgan'
)

# MACCS keys (fixed 167 bits)
df_maccs = generate_fingerprints_dataframe(
    df,
    smiles_col='SMILES_clean',
    type='maccs'
)

print(f"Features: {df_fp.shape[1]}")
# Fingerprint columns named: MorganFP_0, MorganFP_1, ..., MorganFP_2047
# or MACCS_0, MACCS_1, ..., MACCS_166
```

### `calculate_descriptors_dataframe()`

Calculate RDKit 2D molecular descriptors for all valid SMILES.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `smiles_col` (str): Name of SMILES column. Default: `'SMILES'`
- `use_all_rdkit_descriptors` (bool): If True, compute full RDKit descriptor set (~200). If False, use curated subset (25 most common). Default: `False`

**Returns:**
- `pd.DataFrame`: DataFrame with original columns plus descriptors

**Curated Descriptor Set (default):**
- Basic: MolWt, HeavyAtomMolWt, NumAtoms
- Lipinski: NumHDonors, NumHAcceptors, NumRotatableBonds
- Rings: NumAromaticRings, NumAliphaticRings, RingCount
- Surface: TPSA, LabuteASA
- Complexity: BertzCT, FractionCsp3
- Custom: AromaticAtomFraction, VeberViolation, HasQuaternaryAmmonium

**Example:**
```python
from pharmatoxai.featurization import calculate_descriptors_dataframe

# Curated set (25 descriptors)
df_desc = calculate_descriptors_dataframe(
    df,
    smiles_col='SMILES_clean',
    use_all_rdkit_descriptors=False
)

# Full RDKit set (~200 descriptors)
df_desc_full = calculate_descriptors_dataframe(
    df,
    smiles_col='SMILES_clean',
    use_all_rdkit_descriptors=True
)

print(f"Descriptors calculated: {df_desc.shape[1] - df.shape[1]}")
```

### `calculate_2d_descriptors()`

Calculate descriptors for a single SMILES string.

**Parameters:**
- `smiles` (str): SMILES string

**Returns:**
- `dict`: Dictionary of descriptor values, or `None` if SMILES is invalid

**Example:**
```python
from pharmatoxai.featurization import calculate_2d_descriptors

# Single molecule
descriptors = calculate_2d_descriptors('CCO')
print(descriptors['MolWt'])  # 46.07
print(descriptors['NumHDonors'])  # 1

# Invalid SMILES
result = calculate_2d_descriptors('INVALID')
print(result)  # None
```

### `calculate_mordred_dataframe()`

Calculate Mordred molecular descriptors for all valid SMILES.

Mordred provides >1800 descriptors covering topology, geometry, electronic properties, and more. This is the most comprehensive descriptor set but also the slowest.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `smiles_col` (str): Name of SMILES column. Default: `'SMILES'`
- `include_3d` (bool): If True, calculate 3D descriptors (requires 3D coordinates). Default: `False`
- `nproc` (int): Number of parallel processes. Use -1 for all cores. Default: `-1`

**Returns:**
- `pd.DataFrame`: DataFrame with original columns plus Mordred descriptors

**Warning:**
- 3D descriptors are slow and require conformer generation
- Mordred can produce calculation errors (set to NaN automatically)

**Example:**
```python
from pharmatoxai.featurization import calculate_mordred_dataframe

# 2D descriptors only (faster)
df_mordred = calculate_mordred_dataframe(
    df,
    smiles_col='SMILES_clean',
    include_3d=False,
    nproc=-1  # Use all CPU cores
)

# With 3D descriptors (much slower)
df_mordred_3d = calculate_mordred_dataframe(
    df,
    smiles_col='SMILES_clean',
    include_3d=True,
    nproc=4  # Use 4 cores
)

print(f"Mordred features: {df_mordred.shape[1] - df.shape[1]}")
```

### `generate_morgan_fingerprints()`

Generate Morgan fingerprint for a single SMILES string.

**Parameters:**
- `smiles` (str): SMILES string
- `radius` (int): Fingerprint radius. Default: `2`
- `n_bits` (int): Number of bits. Default: `2048`

**Returns:**
- `np.ndarray`: Binary array, or `None` if SMILES is invalid

**Example:**
```python
from pharmatoxai.featurization import generate_morgan_fingerprints

fp = generate_morgan_fingerprints('CCO', radius=2, n_bits=2048)
print(fp.shape)  # (2048,)
print(fp.dtype)  # int8
print(fp.sum())  # Number of bits set to 1
```

### `generate_maccs_fingerprints()`

Generate MACCS keys fingerprint for a single SMILES string.

**Parameters:**
- `smiles` (str): SMILES string

**Returns:**
- `np.ndarray`: Binary array of length 167, or `None` if invalid

**Example:**
```python
from pharmatoxai.featurization import generate_maccs_fingerprints

fp = generate_maccs_fingerprints('CCO')
print(fp.shape)  # (167,)
```

## Common Use Cases

### Basic Fingerprint Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe

# Load and curate
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')

# Generate Morgan fingerprints
df_features = generate_fingerprints_dataframe(
    df,
    smiles_col='SMILES_clean',
    radius=2,
    n_bits=2048,
    type='morgan'
)

print(f"Ready for modeling: {df_features.shape}")
```

### Using RDKit Descriptors

```python
from pharmatoxai.featurization import calculate_descriptors_dataframe

# Curated descriptor set (faster, interpretable)
df_features = calculate_descriptors_dataframe(
    df,
    smiles_col='SMILES_clean',
    use_all_rdkit_descriptors=False
)

# Check calculated descriptors
descriptor_cols = [c for c in df_features.columns if c not in df.columns]
print(f"Calculated {len(descriptor_cols)} descriptors")
print("Sample descriptors:", descriptor_cols[:5])
```

### Combining Multiple Feature Types

```python
# Start with base data
df_features = df.copy()

# Add descriptors
df_features = calculate_descriptors_dataframe(
    df_features,
    smiles_col='SMILES_clean'
)

# Add fingerprints
df_features = generate_fingerprints_dataframe(
    df_features,
    smiles_col='SMILES_clean',
    type='morgan'
)

print(f"Total features: {df_features.shape[1]}")
```

### Using Mordred for Complex Problems

```python
from pharmatoxai.featurization import calculate_mordred_dataframe

# Comprehensive descriptor set
df_mordred = calculate_mordred_dataframe(
    df,
    smiles_col='SMILES_clean',
    include_3d=False,  # 2D only for speed
    nproc=-1
)

# Note: May produce many descriptors with NaN values
# Use feature_cleaning module to handle this
print(f"Mordred features: {df_mordred.shape[1]}")
```

### Calculating Molecular Similarity

```python
from pharmatoxai.featurization import (
    generate_morgan_fingerprints,
    calculate_jaccard_distance
)

# Generate fingerprints for two molecules
fp1 = generate_morgan_fingerprints('CCO', radius=2, n_bits=2048)
fp2 = generate_morgan_fingerprints('CCCO', radius=2, n_bits=2048)

# Calculate Jaccard distance (0 = identical, 1 = completely different)
distance = calculate_jaccard_distance(fp1, fp2)
similarity = 1 - distance

print(f"Similarity: {similarity:.3f}")
```

## Best Practices

1. **Always curate before featurization**: Use `standard_smiles()` to ensure consistent structures
2. **Start simple**: Use Morgan fingerprints or curated RDKit descriptors first
3. **Use appropriate fingerprint size**: 2048 bits is standard, 4096 for larger datasets
4. **Choose radius carefully**: Radius 2 captures most local environments, radius 3 for more specificity
5. **Be careful with Mordred**: It produces many descriptors, requires careful feature cleaning
6. **Avoid 3D descriptors**: Unless specifically needed, 2D descriptors are faster and sufficient
7. **Check for failures**: Invalid SMILES are dropped silently, check row counts
8. **Clean features**: Always apply feature cleaning after descriptor calculation

## Performance Considerations

**Speed comparison (1000 molecules):**
- Morgan fingerprints: ~1 second
- MACCS keys: ~1 second
- RDKit curated descriptors: ~2 seconds
- RDKit all descriptors: ~5 seconds
- Mordred 2D: ~30 seconds
- Mordred 3D: ~10 minutes

**Memory usage:**
- Morgan FP (2048 bits): ~2 KB per molecule
- MACCS (167 bits): ~200 bytes per molecule
- RDKit descriptors (25): ~200 bytes per molecule
- Mordred descriptors (1800): ~15 KB per molecule

**Recommendations:**
- For datasets <10K molecules: Any method works
- For datasets 10K-100K: Prefer fingerprints or RDKit descriptors
- For datasets >100K: Use fingerprints only, or batch processing
- Use `nproc=-1` for Mordred to maximize parallelization

## Integration with Workflow

Complete featurization workflow:

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.feature_cleaning import clean_descriptors
from pharmatoxai.splitting import stratified_split

# 1. Load and curate
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')

# 2. Generate features
df_features = generate_fingerprints_dataframe(
    df,
    smiles_col='SMILES_clean',
    type='morgan'
)

# 3. Split data
train_idx, test_idx, train_df, test_df = stratified_split(
    df_features,
    target_col='Activity',
    test_size=0.2
)

# 4. Ready for training
print(f"Train: {train_df.shape}, Test: {test_df.shape}")
```

## Common Issues and Solutions

**Issue**: Too many descriptors with NaN values

**Solution**: Use feature cleaning module to remove problematic descriptors
```python
from pharmatoxai.feature_cleaning import clean_descriptors

X_clean = clean_descriptors(X, max_nan_frac=0.2)
```

**Issue**: Mordred calculation is too slow

**Solution**: Use 2D descriptors only, increase `nproc`, or use RDKit instead
```python
df_mordred = calculate_mordred_dataframe(
    df,
    include_3d=False,  # Much faster
    nproc=-1
)
```

**Issue**: Fingerprints not capturing structural differences

**Solution**: Increase radius or number of bits
```python
df_fp = generate_fingerprints_dataframe(
    df,
    radius=3,  # Larger environment
    n_bits=4096  # More granularity
)
```

**Issue**: Models perform poorly with descriptors

**Solution**: Combine with fingerprints or use feature selection
```python
# Add fingerprints to descriptors
df_combined = calculate_descriptors_dataframe(df)
df_combined = generate_fingerprints_dataframe(df_combined)
```
