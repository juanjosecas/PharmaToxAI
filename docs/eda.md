# EDA Module

## Overview

The `eda` module provides exploratory data analysis tools for QSAR/QSPR datasets. It includes functions for dataset inspection, statistical summaries, correlation analysis, dimensionality reduction (PCA, UMAP, t-SNE), clustering (K-Means), visualization, and chemical space analysis using molecular scaffolds.

## Theory

**Why Exploratory Data Analysis?**

EDA is the critical first step in any QSAR project. It reveals data quality issues, identifies patterns, detects outliers, and guides modeling decisions. Skipping EDA leads to unreliable models.

**Key EDA Goals:**
1. Understand data distribution and range
2. Detect missing values and outliers
3. Assess feature correlations
4. Visualize chemical space coverage
5. Identify clusters and substructures
6. Guide feature selection and modeling strategy

**Dimensionality Reduction Methods:**

High-dimensional molecular data (100s-1000s of features) is hard to visualize. Dimensionality reduction projects data into 2D or 3D for visualization and interpretation.

1. **PCA (Principal Component Analysis)**:
   - Linear projection maximizing variance
   - Interpretable: PCs are linear combinations of original features
   - Fast and deterministic
   - Assumes linear relationships
   - First PC captures most variance, second PC captures next most, etc.
   - Good for: Understanding feature contributions, detecting outliers, correlated features

2. **t-SNE (t-Distributed Stochastic Neighbor Embedding)**:
   - Non-linear projection preserving local structure
   - Emphasizes local neighborhoods over global structure
   - Stochastic: different runs give different results (use random_state)
   - Slow for large datasets (>10,000 samples)
   - Perplexity parameter controls local/global balance (5-50 typical)
   - Good for: Visualizing clusters, local similarity, exploratory analysis

3. **UMAP (Uniform Manifold Approximation and Projection)**:
   - Non-linear projection preserving both local and global structure
   - Faster than t-SNE
   - More stable across runs
   - Better preserves global relationships
   - Metric parameter important for molecular data (Jaccard for fingerprints)
   - Good for: Chemical space visualization, cluster detection, general-purpose embedding

**When to Use Each:**
- **PCA**: Feature interpretation, variance analysis, linear relationships
- **t-SNE**: Detailed cluster visualization, local structure
- **UMAP**: General-purpose visualization, chemical space, faster than t-SNE

**Correlation Analysis:**

Correlation measures how features relate to each other and the target.

1. **Pearson Correlation**:
   - Measures linear relationships
   - Range: -1 (perfect negative) to +1 (perfect positive), 0 = no correlation
   - Assumes normal distribution
   - Sensitive to outliers

2. **Spearman Correlation**:
   - Measures monotonic relationships (not necessarily linear)
   - Based on rank order
   - More robust to outliers
   - Better for non-normal distributions

3. **Kendall Tau**:
   - Measures ordinal association
   - Most robust to outliers
   - Computationally intensive for large datasets
   - Lower absolute values than Pearson/Spearman

**Clustering (K-Means):**

K-Means groups molecules into K clusters based on feature similarity. Useful for:
- Identifying molecular families
- Stratifying datasets for splitting
- Detecting activity cliffs within clusters
- Understanding structure-activity relationships

## Main Functions

### `basic_counts()`

Compute basic dataset statistics including molecule counts, unique values, and missing data.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `smiles_col` (str): Name of SMILES column
- `target_col` (str): Name of target column

**Returns:**
- `dict`: Dictionary with keys:
  - `'n_molecules'`: Total number of rows
  - `'n_smiles_unique'`: Number of unique SMILES
  - `'n_targets_unique'`: Number of unique target values
  - `'n_missing_smiles'`: Count of missing SMILES
  - `'n_missing_targets'`: Count of missing targets

**Example:**
```python
from pharmatoxai.eda import basic_counts
from pharmatoxai.data_io import load_data

df = load_data('molecules.csv')
counts = basic_counts(df, smiles_col='SMILES', target_col='Activity')

print(f"Total molecules: {counts['n_molecules']}")
print(f"Unique SMILES: {counts['n_smiles_unique']}")
print(f"Unique targets: {counts['n_targets_unique']}")
print(f"Missing SMILES: {counts['n_missing_smiles']}")
print(f"Missing targets: {counts['n_missing_targets']}")

# Check for duplicates
if counts['n_molecules'] > counts['n_smiles_unique']:
    n_duplicates = counts['n_molecules'] - counts['n_smiles_unique']
    print(f"Warning: {n_duplicates} duplicate SMILES found")
```

### `target_summary()`

Compute summary statistics for the target variable.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame
- `target_col` (str): Name of target column

**Returns:**
- `dict`: For numeric targets:
  - `'min'`, `'max'`, `'mean'`, `'median'`, `'std'`, `'mode'`, `'count'`, `'skewness'`, `'kurtosis'`
- For categorical targets:
  - Value counts dictionary

**Example:**
```python
from pharmatoxai.eda import target_summary

# Numeric target
summary = target_summary(df, target_col='Activity')
print(f"Mean: {summary['mean']:.2f}")
print(f"Std: {summary['std']:.2f}")
print(f"Range: [{summary['min']:.2f}, {summary['max']:.2f}]")
print(f"Skewness: {summary['skewness']:.2f}")  # > 0 = right-skewed, < 0 = left-skewed

if abs(summary['skewness']) > 1:
    print("Warning: Highly skewed distribution. Consider log transformation.")

# Categorical target
summary_cat = target_summary(df, target_col='Toxicity_class')
print("Class distribution:")
for class_name, count in summary_cat.items():
    print(f"  {class_name}: {count}")
```

### `correlation_matrix()`

Compute correlation matrix for numeric features.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame (only numeric columns used)
- `method` (str): Correlation method. Options:
  - `'pearson'`: Linear correlation (default)
  - `'spearman'`: Rank correlation (more robust)
  - `'kendall'`: Ordinal correlation (most robust, slowest)

**Returns:**
- `pd.DataFrame`: Correlation matrix

**Example:**
```python
from pharmatoxai.eda import correlation_matrix, plot_correlation_matrix

# Compute Pearson correlation
corr = correlation_matrix(df, method='pearson')

# Find highly correlated features (|r| > 0.9)
high_corr = []
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        if abs(corr.iloc[i, j]) > 0.9:
            high_corr.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))

print(f"Highly correlated feature pairs (|r| > 0.9): {len(high_corr)}")
for feat1, feat2, r in high_corr[:5]:
    print(f"  {feat1} <-> {feat2}: {r:.3f}")

# Visualize
plot_correlation_matrix(corr, figsize=(10, 8))

# Spearman for non-linear relationships
corr_spearman = correlation_matrix(df, method='spearman')
```

### `plot_correlation_matrix()`

Plot correlation heatmap.

**Parameters:**
- `corr` (pd.DataFrame): Correlation matrix from `correlation_matrix()`
- `figsize` (tuple): Figure size. Default: `(8, 7)`

**Example:**
```python
from pharmatoxai.eda import correlation_matrix, plot_correlation_matrix

corr = correlation_matrix(df_features, method='pearson')
plot_correlation_matrix(corr, figsize=(12, 10))
```

### `run_pca()`

Perform PCA on numeric features with optional scaling and NaN handling.

**Parameters:**
- `X` (pd.DataFrame): Feature matrix
- `n_components` (int): Number of principal components. Default: `3`
- `scaler` (str, optional): Scaler type. Options: `'standar'`, `'minmax'`, `'robust'`, `None`. Default: `'standar'`
- `correct_nan` (bool): If True, handle NaN and quasi-constant features. Default: `True`
- `var_threshold` (float): Variance threshold for filtering quasi-constant features. Default: `1e-8`

**Returns:**
- `tuple`: (pca_df, explained_variance, eigenvalues)
  - `pca_df`: DataFrame with PCs
  - `explained_variance`: Variance explained by each PC
  - `eigenvalues`: Eigenvalues of covariance matrix

**Example:**
```python
from pharmatoxai.eda import run_pca
import matplotlib.pyplot as plt

# Perform PCA
pca_df, explained_var, eigenvals = run_pca(
    X,
    n_components=3,
    scaler='standar'
)

# Check variance explained
print("Explained variance:")
for i, var in enumerate(explained_var, 1):
    print(f"  PC{i}: {var*100:.1f}%")
print(f"  Total: {sum(explained_var)*100:.1f}%")

# Plot first two PCs
plt.figure(figsize=(8, 6))
plt.scatter(pca_df['PC1'], pca_df['PC2'], alpha=0.5)
plt.xlabel(f'PC1 ({explained_var[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({explained_var[1]*100:.1f}%)')
plt.title('PCA Projection')
plt.grid(True, alpha=0.3)
plt.show()

# Color by target
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    pca_df['PC1'], 
    pca_df['PC2'], 
    c=y, 
    cmap='viridis',
    alpha=0.6
)
plt.colorbar(scatter, label='Activity')
plt.xlabel(f'PC1 ({explained_var[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({explained_var[1]*100:.1f}%)')
plt.title('PCA colored by Activity')
plt.show()
```

### `run_kmeans()`

Perform K-Means clustering on features.

**Parameters:**
- `X` (pd.DataFrame): Feature matrix
- `n_clusters` (int): Number of clusters
- `scaler` (str): Scaler type. Default: `'standar'`
- `correct_nan` (bool): Handle NaN values. Default: `True`
- `var_threshold` (float): Variance threshold. Default: `1e-8`
- `random_state` (int): Random seed. Default: `42`
- `n_init` (int): Number of K-Means initializations. Default: `10`
- `return_model` (bool): If True, return fitted KMeans model. Default: `False`

**Returns:**
- `pd.Series`: Cluster labels for each molecule
- If `return_model=True`: (pd.Series, KMeans model)

**Example:**
```python
from pharmatoxai.eda import run_kmeans, run_pca
import matplotlib.pyplot as plt

# Cluster molecules
clusters = run_kmeans(
    X,
    n_clusters=5,
    scaler='standar',
    random_state=42
)

print("Cluster distribution:")
print(clusters.value_counts().sort_index())

# Visualize with PCA
pca_df, _, _ = run_pca(X, n_components=2)
plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    pca_df['PC1'],
    pca_df['PC2'],
    c=clusters,
    cmap='tab10',
    alpha=0.6
)
plt.colorbar(scatter, label='Cluster')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('K-Means Clustering (k=5)')
plt.show()

# Analyze target distribution per cluster
import pandas as pd
cluster_analysis = pd.DataFrame({
    'Cluster': clusters,
    'Activity': y
})
summary = cluster_analysis.groupby('Cluster')['Activity'].agg(['count', 'mean', 'std'])
print("\nActivity by cluster:")
print(summary)
```

### `run_tsne()`

Perform t-SNE dimensionality reduction.

**Parameters:**
- `X` (pd.DataFrame): Feature matrix
- `n_components` (int): Number of dimensions (typically 2). Default: `2`
- `perplexity` (float): t-SNE perplexity parameter (5-50 typical). Default: `30.0`

**Returns:**
- `pd.DataFrame`: t-SNE embedding with columns ['tSNE1', 'tSNE2']

**Example:**
```python
from pharmatoxai.eda import run_tsne
import matplotlib.pyplot as plt

# Run t-SNE
tsne_df = run_tsne(X, n_components=2, perplexity=30)

# Visualize
plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    tsne_df['tSNE1'],
    tsne_df['tSNE2'],
    c=y,
    cmap='viridis',
    alpha=0.6,
    s=20
)
plt.colorbar(scatter, label='Activity')
plt.xlabel('t-SNE 1')
plt.ylabel('t-SNE 2')
plt.title('t-SNE Projection')
plt.show()

# Try different perplexity values
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, perp in enumerate([10, 30, 50]):
    tsne = run_tsne(X, perplexity=perp)
    axes[i].scatter(tsne['tSNE1'], tsne['tSNE2'], c=y, cmap='viridis', s=10)
    axes[i].set_title(f'Perplexity = {perp}')
    axes[i].set_xlabel('t-SNE 1')
    axes[i].set_ylabel('t-SNE 2')
plt.tight_layout()
plt.show()
```

### `run_umap()`

Perform UMAP dimensionality reduction.

**Parameters:**
- `X` (pd.DataFrame): Feature matrix
- `n_components` (int): Number of dimensions. Default: `2`
- `metric` (str): Distance metric. Options: `'euclidean'`, `'jaccard'`, `'cosine'`, etc. Default: `'euclidean'`

**Returns:**
- `pd.DataFrame`: UMAP embedding with columns ['UMAP1', 'UMAP2']

**Example:**
```python
from pharmatoxai.eda import run_umap
import matplotlib.pyplot as plt

# Run UMAP
umap_df = run_umap(X, n_components=2, metric='euclidean')

# Visualize
plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    umap_df['UMAP1'],
    umap_df['UMAP2'],
    c=y,
    cmap='viridis',
    alpha=0.6,
    s=20
)
plt.colorbar(scatter, label='Activity')
plt.xlabel('UMAP 1')
plt.ylabel('UMAP 2')
plt.title('UMAP Projection')
plt.show()
```

### `chemical_space_embedding()`

Embed fingerprint space using UMAP or t-SNE (optimized for molecular fingerprints).

**Parameters:**
- `X_fp` (pd.DataFrame): Fingerprint matrix
- `method` (str): Embedding method. Options: `'umap'`, `'tsne'`. Default: `'umap'`
- `metric` (str): Distance metric. Default: `'jaccard'` (recommended for fingerprints)

**Returns:**
- `pd.DataFrame`: 2D embedding with columns ['Dim1', 'Dim2']

**Example:**
```python
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.eda import chemical_space_embedding
import matplotlib.pyplot as plt

# Generate fingerprints
df_fp = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')
X_fp = df_fp.filter(like='MorganFP_')

# Embed chemical space
emb = chemical_space_embedding(
    X_fp,
    method='umap',
    metric='jaccard'  # Best for binary fingerprints
)

# Visualize chemical space
plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    emb['Dim1'],
    emb['Dim2'],
    c=df_fp['Activity'],
    cmap='RdYlGn',
    alpha=0.6,
    s=30
)
plt.colorbar(scatter, label='Activity')
plt.xlabel('Dimension 1')
plt.ylabel('Dimension 2')
plt.title('Chemical Space (UMAP with Jaccard)')
plt.show()

# Compare UMAP vs t-SNE
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

emb_umap = chemical_space_embedding(X_fp, method='umap', metric='jaccard')
axes[0].scatter(emb_umap['Dim1'], emb_umap['Dim2'], c=y, cmap='viridis', s=15)
axes[0].set_title('UMAP (Jaccard)')

emb_tsne = chemical_space_embedding(X_fp, method='tsne')
axes[1].scatter(emb_tsne['Dim1'], emb_tsne['Dim2'], c=y, cmap='viridis', s=15)
axes[1].set_title('t-SNE')

plt.tight_layout()
plt.show()
```

### `plot_scatter()`

Create scatter plot with optional color mapping.

**Parameters:**
- `x` (pd.Series): X-axis values
- `y` (pd.Series): Y-axis values
- `color` (pd.Series, optional): Values for color mapping

**Example:**
```python
from pharmatoxai.eda import plot_scatter

# Simple scatter
plot_scatter(df['MolWt'], df['LogP'])

# With color mapping
plot_scatter(df['MolWt'], df['LogP'], color=df['Activity'])
```

### `plot_histogram()`

Plot histogram with optional KDE.

**Parameters:**
- `series` (pd.Series): Data to plot
- `bins` (int): Number of bins. Default: `30`
- `title` (str, optional): Plot title
- `kde` (bool): Show kernel density estimate. Default: `True`
- `figsize` (tuple): Figure size. Default: `(8, 7)`

**Example:**
```python
from pharmatoxai.eda import plot_histogram

plot_histogram(df['Activity'], bins=50, title='Activity Distribution', kde=True)
```

## Common Use Cases

### Complete EDA Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.eda import (
    basic_counts,
    target_summary,
    correlation_matrix,
    plot_correlation_matrix,
    run_pca,
    chemical_space_embedding,
    plot_histogram
)
import matplotlib.pyplot as plt

# 1. Load data
df = load_data('molecules.csv')
print(f"Loaded {len(df)} molecules\n")

# 2. Basic counts
counts = basic_counts(df, smiles_col='SMILES', target_col='Activity')
print("Dataset Statistics:")
print(f"  Total molecules: {counts['n_molecules']}")
print(f"  Unique SMILES: {counts['n_smiles_unique']}")
print(f"  Duplicates: {counts['n_molecules'] - counts['n_smiles_unique']}")
print(f"  Missing SMILES: {counts['n_missing_smiles']}")
print(f"  Missing targets: {counts['n_missing_targets']}\n")

# 3. Target analysis
summary = target_summary(df, target_col='Activity')
print("Target Summary:")
print(f"  Mean: {summary['mean']:.2f}")
print(f"  Std: {summary['std']:.2f}")
print(f"  Range: [{summary['min']:.2f}, {summary['max']:.2f}]")
print(f"  Skewness: {summary['skewness']:.2f}\n")

# Visualize target distribution
plot_histogram(df['Activity'], bins=40, title='Activity Distribution')

# 4. Curate and generate features
df = standard_smiles(df, smiles_col='SMILES')
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')
X = df_feat.filter(like='MorganFP_')
y = df_feat['Activity']

# 5. Correlation analysis (if additional descriptors available)
if 'MolWt' in df_feat.columns:
    X_desc = df_feat[['MolWt', 'LogP', 'TPSA', 'NumHDonors', 'NumHAcceptors']]
    corr = correlation_matrix(X_desc, method='pearson')
    plot_correlation_matrix(corr)

# 6. Chemical space visualization
emb = chemical_space_embedding(X, method='umap', metric='jaccard')
plt.figure(figsize=(10, 7))
scatter = plt.scatter(emb['Dim1'], emb['Dim2'], c=y, cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='Activity')
plt.title('Chemical Space (UMAP)')
plt.xlabel('Dimension 1')
plt.ylabel('Dimension 2')
plt.show()

# 7. PCA analysis
pca_df, explained_var, _ = run_pca(X, n_components=2)
print(f"\nPCA Explained Variance:")
print(f"  PC1: {explained_var[0]*100:.1f}%")
print(f"  PC2: {explained_var[1]*100:.1f}%")
print(f"  Total: {sum(explained_var)*100:.1f}%")

plt.figure(figsize=(10, 7))
plt.scatter(pca_df['PC1'], pca_df['PC2'], c=y, cmap='viridis', alpha=0.6)
plt.xlabel(f'PC1 ({explained_var[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({explained_var[1]*100:.1f}%)')
plt.colorbar(label='Activity')
plt.title('PCA Projection')
plt.show()
```

### Detecting Outliers

```python
from pharmatoxai.eda import run_pca, target_summary
import numpy as np
import matplotlib.pyplot as plt

# Statistical outliers in target
summary = target_summary(df, 'Activity')
mean = summary['mean']
std = summary['std']
threshold = 3  # 3 standard deviations

outliers = df[np.abs(df['Activity'] - mean) > threshold * std]
print(f"Target outliers (> 3σ): {len(outliers)}")
print(outliers[['SMILES', 'Activity']])

# Structural outliers via PCA
pca_df, _, _ = run_pca(X, n_components=2)

# Mahalanobis distance in PC space
from scipy.spatial.distance import mahalanobis
cov = np.cov(pca_df[['PC1', 'PC2']].T)
mean_pc = pca_df[['PC1', 'PC2']].mean()
distances = pca_df.apply(
    lambda row: mahalanobis(row[['PC1', 'PC2']], mean_pc, np.linalg.inv(cov)),
    axis=1
)

# Flag outliers (> 99th percentile)
threshold_dist = np.percentile(distances, 99)
structural_outliers = distances > threshold_dist

plt.figure(figsize=(10, 7))
plt.scatter(
    pca_df.loc[~structural_outliers, 'PC1'],
    pca_df.loc[~structural_outliers, 'PC2'],
    alpha=0.5,
    label='Normal'
)
plt.scatter(
    pca_df.loc[structural_outliers, 'PC1'],
    pca_df.loc[structural_outliers, 'PC2'],
    c='red',
    marker='x',
    s=100,
    label='Outliers'
)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Structural Outliers in PCA Space')
plt.legend()
plt.show()

print(f"Structural outliers: {structural_outliers.sum()}")
```

### Comparing Dimensionality Reduction Methods

```python
from pharmatoxai.eda import run_pca, run_tsne, run_umap
import matplotlib.pyplot as plt

# Run all three methods
pca_df, explained_var, _ = run_pca(X, n_components=2)
tsne_df = run_tsne(X, n_components=2, perplexity=30)
umap_df = run_umap(X, n_components=2)

# Plot side by side
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].scatter(pca_df['PC1'], pca_df['PC2'], c=y, cmap='viridis', s=15, alpha=0.6)
axes[0].set_title(f'PCA ({sum(explained_var)*100:.1f}% variance)')
axes[0].set_xlabel(f'PC1 ({explained_var[0]*100:.1f}%)')
axes[0].set_ylabel(f'PC2 ({explained_var[1]*100:.1f}%)')

axes[1].scatter(tsne_df['tSNE1'], tsne_df['tSNE2'], c=y, cmap='viridis', s=15, alpha=0.6)
axes[1].set_title('t-SNE')
axes[1].set_xlabel('t-SNE 1')
axes[1].set_ylabel('t-SNE 2')

sc = axes[2].scatter(umap_df['UMAP1'], umap_df['UMAP2'], c=y, cmap='viridis', s=15, alpha=0.6)
axes[2].set_title('UMAP')
axes[2].set_xlabel('UMAP 1')
axes[2].set_ylabel('UMAP 2')

plt.colorbar(sc, ax=axes[2], label='Activity')
plt.tight_layout()
plt.show()
```

### Cluster Analysis

```python
from pharmatoxai.eda import run_kmeans, run_pca
import pandas as pd
import matplotlib.pyplot as plt

# Determine optimal number of clusters (elbow method)
inertias = []
k_range = range(2, 11)

for k in k_range:
    clusters, model = run_kmeans(X, n_clusters=k, return_model=True)
    inertias.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertias, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.grid(True)
plt.show()

# Use optimal k (e.g., 4)
clusters = run_kmeans(X, n_clusters=4, random_state=42)

# Analyze clusters
pca_df, _, _ = run_pca(X, n_components=2)
cluster_df = pd.DataFrame({
    'PC1': pca_df['PC1'],
    'PC2': pca_df['PC2'],
    'Cluster': clusters,
    'Activity': y
})

# Plot clusters
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Clusters in PCA space
for cluster_id in sorted(cluster_df['Cluster'].unique()):
    mask = cluster_df['Cluster'] == cluster_id
    axes[0].scatter(
        cluster_df.loc[mask, 'PC1'],
        cluster_df.loc[mask, 'PC2'],
        label=f'Cluster {cluster_id}',
        alpha=0.6,
        s=30
    )
axes[0].set_xlabel('PC1')
axes[0].set_ylabel('PC2')
axes[0].set_title('Clusters in PCA Space')
axes[0].legend()

# Activity distribution per cluster
cluster_df.boxplot(column='Activity', by='Cluster', ax=axes[1])
axes[1].set_xlabel('Cluster')
axes[1].set_ylabel('Activity')
axes[1].set_title('Activity Distribution by Cluster')
plt.suptitle('')  # Remove default title
plt.tight_layout()
plt.show()

# Statistical summary per cluster
summary = cluster_df.groupby('Cluster')['Activity'].agg(['count', 'mean', 'std', 'min', 'max'])
print("\nCluster Statistics:")
print(summary)
```

## Best Practices

1. **Start with basic counts**: Check data quality before complex analysis
2. **Inspect target distribution**: Detect skewness, outliers, imbalance
3. **Visualize before modeling**: EDA reveals data issues models can't fix
4. **Use appropriate dimensionality reduction**: PCA for interpretation, UMAP/t-SNE for visualization
5. **Check correlations**: Remove redundant features
6. **Identify outliers**: Decide whether to remove or investigate
7. **Analyze clusters**: Understand structural families and activity patterns
8. **Color by target**: Always visualize projections colored by activity
9. **Document findings**: EDA insights guide modeling decisions
10. **Iterate**: EDA is not one-time; revisit after data changes

## Interpretation Guidelines

**PCA Explained Variance:**
- > 80% in first 2 PCs: Low-dimensional structure, features highly correlated
- 50-80%: Moderate complexity
- < 50%: High-dimensional data, consider more PCs or non-linear methods

**Correlation:**
- |r| > 0.9: Very strong, consider removing one feature
- |r| 0.7-0.9: Strong correlation
- |r| 0.4-0.7: Moderate correlation
- |r| < 0.4: Weak correlation

**Clustering:**
- Clear separation: Distinct molecular families
- Overlapping clusters: Continuous chemical space
- Large variance within clusters: Heterogeneous families
- Activity differences between clusters: Structure-activity relationships

## Integration with Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles, remove_outliers
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.eda import (
    basic_counts,
    target_summary,
    run_pca,
    chemical_space_embedding
)
from pharmatoxai.splitting import stratified_split
from pharmatoxai.training import train_qsar_regression
import matplotlib.pyplot as plt

# EDA-guided workflow
df = load_data('molecules.csv')

# 1. Initial inspection
counts = basic_counts(df, 'SMILES', 'Activity')
summary = target_summary(df, 'Activity')
print(f"Dataset: {counts['n_molecules']} molecules")
print(f"Skewness: {summary['skewness']:.2f}")

# 2. Decide on transformation based on skewness
if abs(summary['skewness']) > 1:
    print("Applying log transformation due to skewness")
    df['Activity_log'] = np.log1p(df['Activity'])
    target_col = 'Activity_log'
else:
    target_col = 'Activity'

# 3. Curate
df = standard_smiles(df, smiles_col='SMILES')
df = remove_outliers(df, target_col=target_col, method='iqr')

# 4. Generate features
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')
X = df_feat.filter(like='MorganFP_')
y = df_feat[target_col]

# 5. Check chemical space coverage
emb = chemical_space_embedding(X, method='umap', metric='jaccard')
plt.scatter(emb['Dim1'], emb['Dim2'], c=y, cmap='viridis', alpha=0.5)
plt.colorbar(label=target_col)
plt.title('Chemical Space Coverage')
plt.show()

# 6. Proceed with modeling
train_idx, test_idx, _, _ = stratified_split(df_feat, target_col=target_col)
result = train_qsar_regression(
    X.iloc[train_idx],
    y.iloc[train_idx],
    model_type='xgboost'
)
```

## Common Issues and Solutions

**Issue**: PCA explains very little variance
- **Solution**: Data is high-dimensional and non-linear, use UMAP or t-SNE instead

**Issue**: t-SNE looks different every run
- **Solution**: Set `random_state=42` for reproducibility, t-SNE is inherently stochastic

**Issue**: UMAP creates disconnected clusters
- **Solution**: Adjust n_neighbors parameter (not exposed, use defaults), or data truly has distinct groups

**Issue**: All features highly correlated
- **Solution**: Likely fingerprint data (expected), use dimensionality reduction or feature selection

**Issue**: KMeans gives poor clusters
- **Solution**: Data may not have natural clusters, try different k values, or data is continuous

**Issue**: Outliers dominate visualization
- **Solution**: Remove outliers before plotting, use robust scaling, or plot with transparency
