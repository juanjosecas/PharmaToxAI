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


# ============================================================
# Variable inspection
# ============================================================


def detect_variable_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "continuous"
    return "categorical"

def basic_counts(
    df: pd.DataFrame,
    smiles_col: str,
    target_col: str
) -> Dict[str, int]:
    """
    Compute basic counts for the dataset.
    
    Args:
        df: Input DataFrame
        smiles_col: Name of the SMILES column
        target_col: Name of the target column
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
        "n_missing_targets": n_missing_targets
    }

def summarize_continuous(series: pd.Series) -> Dict[str, float]:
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
    }


def summarize_categorical(series: pd.Series) -> Dict:
    s = series.dropna()
    if s.empty:
        raise ValueError("Series is empty after dropping NA")

    vc = s.value_counts()

    return {
        "count": int(s.count()),
        "n_categories": int(vc.shape[0]),
        "categories": vc.to_dict(),
    }


# ============================================================
# Correlation analysis
# ============================================================


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        raise ValueError("No numeric columns found")
    return num.corr(method=method)


def plot_correlation_matrix(corr: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True)
    plt.tight_layout()
    plt.show()


# ============================================================
# Dimensionality reduction & clustering
# ============================================================


def run_pca(X: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    pca = PCA(n_components=n_components, random_state=42)
    Z = pca.fit_transform(Xs)

    cols = [f"PC{i+1}" for i in range(n_components)]
    return pd.DataFrame(Z, index=X.index, columns=cols)


def run_kmeans(X: pd.DataFrame, n_clusters: int) -> pd.Series:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(Xs)

    return pd.Series(labels, index=X.index, name="cluster")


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

    cols = [f"tSNE{i+1}" for i in range(n_components)]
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

    cols = [f"UMAP{i+1}" for i in range(n_components)]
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
# Plotting utilities
# ============================================================


def plot_histogram(series: pd.Series) -> None:
    plt.figure()
    sns.histplot(series.dropna(), bins=40)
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

def full_eda_report(
    df: pd.DataFrame,
    smiles_col: str,
    target_col: str
) -> None:
    """
    Generate a full EDA report including variable summaries,
    correlation matrix, and basic plots.
    
    Args:
        df: Input DataFrame
        smiles_col: Name of the SMILES column
        target_col: Name of the target column
    """

    
    print("\n=== Target Summary ===")
    target_sum = target_summary(df, target_col, plot=True)
    print(target_sum)
    
    print("\n=== Correlation Matrix ===")
    corr = correlation_matrix(df.select_dtypes(include=[np.number]))
    print(corr)
    plot_correlation_matrix(corr)

    # the dimensionality reduction and clustering can be added here as needed
    print("\n=== Dimensionality Reduction & Clustering ===")
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if num_df.shape[1] >= 2:
        pca_df = run_pca(num_df)
        print("PCA Result:")
        print(pca_df.head())
        plot_scatter(pca_df["PC1"], pca_df["PC2"], color=df.loc[pca_df.index, target_col])

# ============================================================

