"""
Simple EDA utilities for QSAR/QSPR datasets.
Inspection, summaries, correlations, projections, plots.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

import umap

"""
EDA utilities for QSAR/QSPR datasets.

EDA means Exploratory Data Analysis, which involves
summarizing the main characteristics of datasets, often with visual methods.

This module provides functions for:
- Variable inspection and summarization
- Correlation analysis
- Dimensionality reduction and clustering
- Chemical space embedding using molecular fingerprints

We could expand this module further with additional EDA techniques as needed. Like:
- Advanced visualization methods
- Statistical tests
- Interactive plots



"""


# ============================================================
# Variable inspection
# ============================================================


def detect_variable_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "continuous"
    return "categorical"


def basic_counts(df: pd.DataFrame, smiles_col: str, target_col: str) -> Dict[str, int]:
    """
    Compute basic counts for the dataset.

    Args:
        df: Input DataFrame
        smiles_col: Name of the SMILES column
        target_col: Name of the target column

    Returns:
        Dictionary with counts:
            - n_molecules
            - n_smiles_unique
            - n_targets_unique
            - n_missing_smiles
            - n_missing_targets

    Example:
        counts = basic_counts(df, 'SMILES', 'Activity')
        print(counts)

    """
    n_molecules = df.shape[0]
    n_smiles_unique = df[smiles_col].nunique() if smiles_col in df.columns else 0
    n_targets_unique = df[target_col].nunique() if target_col in df.columns else 0
    n_missing_smiles = df[smiles_col].isna().sum() if smiles_col in df.columns else 0
    n_missing_targets = df[target_col].isna().sum() if target_col in df.columns else 0

    return {
        "n_molecules": n_molecules,
        "n_smiles_unique": n_smiles_unique,
        "n_targets_unique": n_targets_unique,
        "n_missing_smiles": n_missing_smiles,
        "n_missing_targets": n_missing_targets,
    }


def summarize_continuous(series: pd.Series) -> Dict[str, float]:
    """
    Summarize a continuous variable.

    Args:
        series: Input pandas Series

    Example:
        summary = summarize_continuous(df['Activity'])
        print(summary)

    """

    # count NA values
    nan_count = series.isna().sum()

    s = series.dropna()
    if s.empty:
        raise ValueError("Series is empty after dropping NA")

    mode = s.mode()
    mode_val = mode.iloc[0] if not mode.empty else np.nan

    return {
        "count": int(s.count()),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "mode": float(mode_val),
        "std": float(s.std()),
        "min": float(s.min()),
        "max": float(s.max()),
        "skewness": float(s.skew()),
        "kurtosis": float(s.kurtosis()),
        "nan_count": int(nan_count),
    }


def summarize_categorical(series: pd.Series) -> Dict:
    nan_count = series.isna().sum()

    s = series.dropna()
    if s.empty:
        raise ValueError("Series is empty after dropping NA")

    vc = s.value_counts()

    return {
        "count": int(s.count()),
        "n_categories": int(vc.shape[0]),
        "categories": vc.to_dict(),
        "most_frequent": vc.idxmax(),
        "most_frequent_count": int(vc.max()),
        "least_frequent": vc.idxmin(),
        "least_frequent_count": int(vc.min()),
        "nan_count": int(nan_count),
    }


# ============================================================
# Correlation analysis
# ============================================================


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """
    Compute the correlation matrix for numeric variables in the DataFrame.

    Args:
        df: Input DataFrame
        method: Correlation method ('pearson', 'spearman', 'kendall')

    Methods:
        - 'pearson': Standard correlation coefficient. Measures linear correlation.
        - 'spearman': Spearman rank correlation. Measures monotonic relationships (it means it assesses how well the relationship between two variables can be described using a monotonic function).
        - 'kendall': Kendall Tau correlation. Measures ordinal association between two variables.

    Advice:
        - Use 'pearson' for linear relationships.
        - Use 'spearman' or 'kendall' for non-linear but monotonic relationships
        - 'kendall' is more robust to outliers but computationally intensive for large datasets.

    Returns:
        Correlation matrix as a DataFrame.


    """
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        raise ValueError("No numeric columns found")
    return num.corr(method=method)


def plot_correlation_matrix(corr: pd.DataFrame, figsize=(8, 7), *kwargs) -> None:
    plt.figure(figsize=figsize)
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True)
    plt.tight_layout()
    plt.show()


# ============================================================
# Dimensionality reduction & clustering
# ============================================================


def run_pca(X: pd.DataFrame, n_components: int = 3, scaler="standar") -> pd.DataFrame:
    """
    Perform PCA on the dataset.

    Principal Component Analysis (PCA) is a dimensionality reduction technique
    that transforms the data into a new coordinate system such that the greatest
    variance by any projection of the data comes to lie on the first coordinate
    (called the first principal component), the second greatest variance on the
    second coordinate, and so on.

    Args:
        X: Input DataFrame with numeric features
        n_components: Number of principal components to compute
        scaler: Type of scaler to use ('standar', 'minmax', 'robust')

    Returns:
        DataFrame with principal components as columns.
        Also returns explained variance ratio and eigenvalues.

    Example:
        pca_df, explained_variance, eigenvalues = run_pca(df_numeric, n_components=2, scaler='standar')
        print(pca_df.head())
        print("Explained Variance:", explained_variance)
        print("Eigenvalues:", eigenvalues)

        Basic plotting:
        plt.scatter(pca_df['PC1'], pca_df['PC2'])
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.show()


    """

    if scaler == "standar":
        scaler = StandardScaler()
    elif scaler == "minmax":
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()
    elif scaler == "robust":
        from sklearn.preprocessing import RobustScaler

        scaler = RobustScaler()
    else:
        raise ValueError("scaler must be 'standar', 'minmax', or 'robust'")

    Xs = scaler.fit_transform(X.values)

    pca = PCA(n_components=n_components, random_state=42)
    Z = pca.fit_transform(Xs)

    cols = [f"PC{i + 1}" for i in range(n_components)]

    # Explained variance ratio can be useful for analysis
    explained_variance = pca.explained_variance_ratio_

    # eigenvalues can also be informative
    eigenvalues = pca.singular_values_

    return pd.DataFrame(Z, index=X.index, columns=cols), explained_variance, eigenvalues


def run_kmeans(
    X: pd.DataFrame,
    n_clusters: int,
    scaler="standar",
    random_state=42,
    n_init=10,
    automatic_cluster_number: bool = False,
    return_model: bool = False,
) -> pd.Series:
    """
    Perform KMeans clustering on the dataset.

    KMeans is an unsupervised machine learning algorithm used for clustering data points
    into a predefined number of clusters (n_clusters). The algorithm partitions the data
    into clusters such that the sum of squared distances between data points and their
    respective cluster centroids is minimized.

    Args:
        X: Input DataFrame with numeric features
        n_clusters: Number of clusters to form
        scaler: Type of scaler to use ('standar', 'minmax', 'robust')
        random_state: Random seed for reproducibility
        n_init: Number of time the k-means algorithm will be run with different centroid seeds

    Returns:
        Series with cluster labels for each data point.

    Example:
        clusters = run_kmeans(df_numeric, n_clusters=3, scaler='standar')
        print(clusters.head())

        We can plot the clusters after dimensionality reduction:
        pca_df, _, _ = run_pca(df_numeric, n_components=2, scaler='standar')
        plt.scatter(pca_df['PC1'], pca_df['PC2'], c=clusters, cmap='viridis')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.colorbar(label='Cluster')
        plt.show()

        if we have already a pca_df:
        plt.scatter(pca_df['PC1'], pca_df['PC2'], c=clusters, cmap='viridis')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.colorbar(label='Cluster')
        plt.show()




    """

    if scaler == "standar":
        scaler = StandardScaler()
    elif scaler == "minmax":
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()
    elif scaler == "robust":
        from sklearn.preprocessing import RobustScaler

        scaler = RobustScaler()
    else:
        raise ValueError("scaler must be 'standar', 'minmax', or 'robust'")
    Xs = scaler.fit_transform(X.values)

    if automatic_cluster_number:
        # Elbow method to determine optimal number of clusters
        from sklearn.metrics import silhouette_score

        max_k = min(10, X.shape[0] - 1)  # avoid having more clusters than samples
        best_k = 2
        best_score = -1
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=random_state, n_init=n_init, max_iter=300)
            labels = km.fit_predict(Xs)
            score = silhouette_score(Xs, labels)
            if score > best_score:
                best_k = k
                best_score = score
        n_clusters = best_k
        print(f"Optimal number of clusters determined: {n_clusters}")
    elif n_clusters <= 1:
        raise ValueError("n_clusters must be greater than 1")
    elif n_clusters >= X.shape[0]:
        raise ValueError("n_clusters must be less than number of samples")
    else:
        pass

    km = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
        max_iter=300
    )

    labels = km.fit_predict(Xs)
    series = pd.Series(labels, index=X.index, name="cluster")

    if return_model:
        return series, km


    return series

def run_tsne(
    X: pd.DataFrame, n_components: int = 2, perplexity: float = 30.0
) -> pd.DataFrame:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=42,
        init="pca",
    )
    Z = tsne.fit_transform(Xs)

    cols = [f"tSNE{i + 1}" for i in range(n_components)]
    return pd.DataFrame(Z, index=X.index, columns=cols)


def run_umap(
    X: pd.DataFrame, n_components: int = 2, metric: str = "euclidean"
) -> pd.DataFrame:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    reducer = umap.UMAP(
        n_components=n_components,
        metric=metric,
        random_state=42,
    )
    Z = reducer.fit_transform(Xs)

    cols = [f"UMAP{i + 1}" for i in range(n_components)]
    return pd.DataFrame(Z, index=X.index, columns=cols)


# ============================================================
# Chemical space (fingerprints)
# ============================================================


def chemical_space_embedding(
    X_fp: pd.DataFrame, method: str = "umap", metric: str = "jaccard"
) -> pd.DataFrame:
    if method == "umap":
        reducer = umap.UMAP(
            n_components=2,
            metric=metric,
            random_state=42,
        )
        Z = reducer.fit_transform(X_fp.values)
    elif method == "tsne":
        Z = TSNE(
            n_components=2,
            metric="euclidean",
            random_state=42,
        ).fit_transform(X_fp.values)
    else:
        raise ValueError("method must be 'umap' or 'tsne'")

    return pd.DataFrame(Z, index=X_fp.index, columns=["Dim1", "Dim2"])


# ============================================================
# Simple Plotting utilities
# ============================================================


def plot_histogram(
    series: pd.Series, bins=30, title=None, kde=True, figsize=(8, 7)
) -> None:
    plt.figure(figsize=figsize)
    sns.histplot(series.dropna(), bins=bins, kde=kde)
    plt.title(title if title else series.name)
    plt.tight_layout()
    plt.show()


def plot_scatter(x: pd.Series, y: pd.Series, color: Optional[pd.Series] = None) -> None:
    plt.figure()
    if color is not None:
        plt.scatter(x, y, c=color, cmap="viridis", s=15)
        plt.colorbar(label=color.name)
    else:
        plt.scatter(x, y, s=15)
    plt.xlabel(x.name)
    plt.ylabel(y.name)
    plt.tight_layout()
    plt.show()


def plot_3d(
    df: pd.DataFrame, cols: List[str], color: Optional[pd.Series] = None
) -> None:
    if len(cols) != 3:
        raise ValueError("cols must have length 3")

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    if color is not None:
        sc = ax.scatter(
            df[cols[0]], df[cols[1]], df[cols[2]], c=color, cmap="viridis", s=15
        )
        fig.colorbar(sc, ax=ax)
    else:
        ax.scatter(df[cols[0]], df[cols[1]], df[cols[2]], s=15)

    ax.set_xlabel(cols[0])
    ax.set_ylabel(cols[1])
    ax.set_zlabel(cols[2])
    plt.tight_layout()
    plt.show()
