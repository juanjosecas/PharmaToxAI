"""
Simple EDA utilities for QSAR/QSPR datasets.
Inspection, summaries, correlations, projections, plots, scaffolds.
"""

import numpy as np
import pandas as pd
from collections import Counter
from typing import Dict, List, Optional, Any, Iterable, Tuple

import warnings

import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ============================================================
# Dataset inspection
# ============================================================


def configure_columns(
    df: pd.DataFrame, smiles_col: str, target_col: str
) -> Dict[str, Any]:
    """
    Configure and validate SMILES and target columns.

    Args:
        df: Input DataFrame
        smiles_col: Name of the SMILES column
        target_col: Name of the target column

    Returns:
        Dictionary with column configuration:
        - smiles_col: SMILES column name
        - target_col: Target column name
        - extra_cols: List of remaining column names

    Raises:
        ValueError: If columns don't exist in DataFrame

    Example:
        cfg = configure_columns(df, smiles_col="SMILES", target_col="Activity")
    """
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in DataFrame")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    extra_cols = [col for col in df.columns if col not in [smiles_col, target_col]]

    return {
        "smiles_col": smiles_col,
        "target_col": target_col,
        "extra_cols": extra_cols,
    }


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


def target_summary(df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    """
    Compute summary statistics for the target column.

    For numeric: min, max, mean, median. For non-numeric: value counts.

    Args:
        df: Input DataFrame
        target_col: Name of the target column

    Returns:
        Dictionary with summary statistics

    Raises:
        ValueError: If column doesn't exist or is empty

    Example:
        summary = target_summary(df, target_col="Activity")
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    col_data = df[target_col]

    if col_data.isna().all():
        raise ValueError(
            f"Target column '{target_col}' is empty (all values are missing)"
        )

    col_data_clean = col_data.dropna()

    if pd.api.types.is_numeric_dtype(col_data_clean):
        return {
            "min": float(col_data_clean.min()),
            "max": float(col_data_clean.max()),
            "mean": float(col_data_clean.mean()),
            "median": float(col_data_clean.median()),
            "std": float(col_data_clean.std()),
            "mode": float(col_data_clean.mode().iloc[0]),
            "count": int(col_data_clean.count()),
            "skewness": float(col_data_clean.skew()),
            "kurtosis": float(col_data_clean.kurt()),
        }

    value_counts = col_data_clean.value_counts()
    return {str(k): int(v) for k, v in value_counts.items()}


# ============================================================
# Variable inspection
# ============================================================


def determine_task_type(df, target_col, threshold=10):
    """
    Determina si la tarea es regresión o clasificación.
    """
    series = df[target_col].dropna()
    unique_values = series.unique()
    n_unique = len(unique_values)

    # 1. Si hay pocos valores únicos, es clasificación (o regresión con muy poca resolución)
    if n_unique <= threshold:
        return "classification"  # is_regression = False

    # 2. Si es float, verificar si realmente actúa como continuo
    if series.dtype in (np.float32, np.float64):
        # Si todos los valores son enteros (ej. 1.0, 2.0), evaluar cardinalidad
        is_really_int = np.array_equal(unique_values, unique_values.astype(int))
        if is_really_int and n_unique < threshold * 2:  # Margen para enteros
            return "classification"
        return "regression"

    return "classification"

def detect_variable_type(series: pd.Series) -> str:
    """
    Detect whether a variable is continuous or categorical.

    Example:
        vtype = detect_variable_type(df["Activity"])
    """
    if pd.api.types.is_numeric_dtype(series):
        return "continuous"
    return "categorical"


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


def summarize_categorical(series: pd.Series) -> Dict[str, Any]:
    """
    Summarize a categorical variable.

    Example:
        summary = summarize_categorical(df["Assay"])
    """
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
        - 'spearman': Spearman rank correlation. Measures monotonic relationships.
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
    """
    Plot a correlation heatmap from a correlation matrix.

    Example:
        corr = correlation_matrix(df)
        plot_correlation_matrix(corr)
    """
    plt.figure(figsize=figsize)
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True)
    plt.tight_layout()
    plt.show()


# ============================================================
# Dimensionality reduction & clustering
# ============================================================


def run_pca(
    X: pd.DataFrame,
    n_components: int = 4,
    scaler: str | None = "standar",
    correct_nan: bool = True,
    var_threshold: float = 1e-8,
) -> tuple:
    """
    Perform PCA on a numeric dataset with optional NaN correction.

    Returns:
        - DataFrame with PCs
        - explained variance ratio
        - eigenvalues
    """
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

    # -------------------------
    # 0. Force numeric
    # -------------------------
    X = X.apply(pd.to_numeric, errors="coerce")

    # -------------------------
    # 1. NaN / inf correction
    # -------------------------
    if correct_nan:
        # replace inf
        X = X.replace([np.inf, -np.inf], np.nan)

        # drop quasi-constant columns (very important for PCA)
        var = X.var(skipna=True)
        keep = var > var_threshold
        X = X.loc[:, keep]

        # median imputation (EDA-safe)
        med = X.median()
        X = X.fillna(med)

    # -------------------------
    # 2. Scaler selection
    # -------------------------
    if scaler == "standar":
        sc = StandardScaler()
    elif scaler == "minmax":
        sc = MinMaxScaler()
    elif scaler == "robust":
        sc = RobustScaler()
    elif scaler is None:
        sc = None
    else:
        raise ValueError("scaler must be 'standar', 'minmax', 'robust' or None")

    # -------------------------
    # 3. Prepare input
    # -------------------------
    X_input = X.values
    indices = X.index

    # -------------------------
    # 4. Scaling
    # -------------------------
    Xs = sc.fit_transform(X_input) if sc else X_input

    # -------------------------
    # 5. PCA
    # -------------------------
    pca = PCA(n_components=n_components, random_state=42)
    Z = pca.fit_transform(Xs)

    cols = [f"PC{i + 1}" for i in range(Z.shape[1])]
    pca_df = pd.DataFrame(Z, index=indices, columns=cols)

    explained_variance = pca.explained_variance_ratio_
    eigenvalues = pca.explained_variance_

    return pca_df, explained_variance, eigenvalues


def run_kmeans(
    X: pd.DataFrame,
    n_clusters: int,
    scaler="standar",
    correct_nan: bool = True,
    var_threshold: float = 1e-8,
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

    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

    # -------------------------
    # 1. NaN / inf correction
    # -------------------------
    if correct_nan:
        # replace inf
        X = X.replace([np.inf, -np.inf], np.nan)

        # drop quasi-constant columns (very important for PCA)
        var = X.var(skipna=True)
        keep = var > var_threshold
        X = X.loc[:, keep]

        # median imputation (EDA-safe)
        med = X.median()
        X = X.fillna(med)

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
            km = KMeans(
                n_clusters=k, random_state=random_state, n_init=n_init, max_iter=300
            )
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
        max_iter=300,
    )

    labels = km.fit_predict(Xs)
    series = pd.Series(labels, index=X.index, name="cluster")

    if return_model:
        return series, km

    return series


def run_tsne(
    X: pd.DataFrame, n_components: int = 2, perplexity: float = 30.0
) -> pd.DataFrame:
    """
    Run t-SNE on scaled numeric features.

    Example:
        tsne_df = run_tsne(df_numeric, n_components=2, perplexity=30.0)
        plt.scatter(tsne_df["tSNE1"], tsne_df["tSNE2"], s=10)
        plt.xlabel("tSNE1")
        plt.ylabel("tSNE2")
        plt.show()
    """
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
    """
    Run UMAP on scaled numeric features.

    Example:
        umap_df = run_umap(df_numeric, n_components=2)
        plt.scatter(umap_df["UMAP1"], umap_df["UMAP2"], s=10)
        plt.xlabel("UMAP1")
        plt.ylabel("UMAP2")
        plt.show()
    """
    import umap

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
    """
    Embed fingerprint space using UMAP or t-SNE.

    Example:
        emb = chemical_space_embedding(fp_df, method="umap", metric="jaccard")
        plt.scatter(emb["Dim1"], emb["Dim2"], s=10)
        plt.xlabel("Dim1")
        plt.ylabel("Dim2")
        plt.show()
    """
    if method == "umap":
        import umap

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
    """
    Plot a histogram for a series.

    Example:
        plot_histogram(df["Activity"], bins=30)
    """
    plt.figure(figsize=figsize)
    sns.histplot(series.dropna(), bins=bins, kde=kde)
    plt.title(title if title else series.name)
    plt.tight_layout()
    plt.show()


def plot_scatter(x: pd.Series, y: pd.Series, color: Optional[pd.Series] = None) -> None:
    """
    Scatter plot with optional color mapping.

    Example:
        plot_scatter(df["MolWt"], df["Activity"])
    """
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
    """
    3D scatter plot from three columns.

    Example:
        plot_3d(pca_df, cols=["PC1", "PC2", "PC3"])
    """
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


# ============================================================
# Scaffolds & structure plots
# ============================================================


def smiles_to_mols(smiles: Iterable[str]):
    """
    Deprecated wrapper for pharmatoxai.featurization.smiles_to_mols().

    Unlike the old EDA implementation, invalid SMILES are preserved as None
    to keep alignment with the input iterable.

    Args:
        smiles: Iterable of SMILES strings
    Returns:
        List of RDKit Mol objects or None values

    Example:
        mols = smiles_to_mols(["CCO", "c1ccccc1", "invalid_smiles"])

    if we have a Pandas with a SMILES column, we can do:
        mols = smiles_to_mols(df["SMILES"])

    then we add the column to the dataframe:
        df["Molecule"] = mols

    """
    from pharmatoxai.featurization import smiles_to_mols as _canonical_smiles_to_mols

    warnings.warn(
        "pharmatoxai.eda.smiles_to_mols() is deprecated. "
        "Use pharmatoxai.featurization.smiles_to_mols() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _canonical_smiles_to_mols(smiles)


def plot_molecules(
    mols,
    legends: List[str] | None = None,
    n_cols: int = 5,
    mol_size: tuple = (200, 200),
):
    from rdkit.Chem import Draw

    """
    Plot a grid of molecules.
    Args:
        mols: List of RDKit Mol objects
        legends: Optional list of legends for each molecule
        n_cols: Number of columns in the grid
        mol_size: Size of each molecule image (width, height)
    Returns:
        RDKit image object with the plotted molecules

    example:
        img = plot_molecules(mol_list, legends=["Mol1", "Mol2"], n_cols=3)
        img.show()
    """
    return Draw.MolsToGridImage(
        mols,
        molsPerRow=n_cols,
        subImgSize=mol_size,
        legends=legends,
        useSVG=False,
    )


def get_scaffold(mol) -> str | None:
    """
    Return Bemis–Murcko scaffold as SMILES.

    Args:
        mol: RDKit Mol object
    Returns:
        Scaffold SMILES or None if not found

    Example:
        scaffold_smi = get_scaffold(mol)


    """
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception:
        return None


def compute_scaffolds(smiles: Iterable[str]) -> pd.Series:
    """
    Compute Bemis–Murcko scaffolds for a list of SMILES strings.

    Args:
        smiles: Iterable of SMILES strings

    Returns:
        Pandas Series of scaffold SMILES

    Example:
        scaffold_series = compute_scaffolds(smiles_list)

    """

    from pharmatoxai.featurization import smiles_to_mols as _canonical_smiles_to_mols

    mols = _canonical_smiles_to_mols(smiles)
    scaffolds = [get_scaffold(m) for m in mols]

    return pd.Series(scaffolds, name="scaffold").dropna()


def plot_scaffold_frequencies(
    scaffold_series: pd.Series,
    top_n: int = 10,
):
    """
    Barplot of most frequent Bemis–Murcko scaffolds.
    Args:
        scaffold_series: Series of scaffold SMILES
        top_n: Number of top scaffolds to plot
    Returns:
        None (displays plot)

    Example:
        plot_scaffold_frequencies(scaffold_series, top_n=10)
    """
    counts = scaffold_series.value_counts().head(top_n)

    plt.figure(figsize=(6, 4))
    plt.barh(range(len(counts)), counts.values)
    plt.yticks(range(len(counts)), counts.index)
    plt.xlabel("Count")
    plt.title("Top Bemis–Murcko scaffolds")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def plot_top_scaffolds(
    scaffold_series: pd.Series,
    top_n: int = 12,
    n_cols: int = 4,
):
    """
    Plot the most frequent Bemis–Murcko scaffolds.

    Args:
        scaffold_series: Series of scaffold SMILES
        top_n: Number of top scaffolds to plot
        n_cols: Number of columns in the grid plot
    Returns:
        RDKit image object with the plotted scaffolds

    example:
        img = plot_top_scaffolds(scaffold_series, top_n=9, n_cols=3)
        img.show()

    """
    top_scaffolds = scaffold_series.value_counts().head(top_n).index
    from rdkit import Chem

    mols = [Chem.MolFromSmiles(smi) for smi in top_scaffolds]
    legends = [f"n={scaffold_series.value_counts()[smi]}" for smi in top_scaffolds]

    return plot_molecules(mols, legends=legends, n_cols=n_cols)


def scaffold_diversity(scaffold_series: pd.Series) -> dict:
    """
    Basic scaffold diversity metrics.

    Args:
        scaffold_series: Series of scaffold SMILES

    Returns:
        Dictionary with diversity metrics
    Example:
        metrics = scaffold_diversity(scaffold_series)
    """
    n_mols = scaffold_series.shape[0]
    counts = scaffold_series.value_counts()

    return {
        "n_molecules": n_mols,  # Total number of molecules, are really the number of SMILES processed?
        "n_scaffolds": counts.size,
        "scaffold_to_mol_ratio": counts.size / n_mols,
        "top_scaffold_fraction": counts.iloc[0] / n_mols,
    }


def intra_scaffold_similarity(smiles: List[str], radius=2, nbits=2048):
    """
    Compute pairwise Tanimoto similarities within a set of molecules sharing the same scaffold.

    Args:
        smiles: List of SMILES strings
        radius: Radius of the Morgan fingerprint (default: 2)
        nbits: Number of bits in the fingerprint (default: 2048)
    Returns:
        Numpy array of pairwise Tanimoto similarities

    Example:
        sims = intra_scaffold_similarity(smiles_list)

    """

    from rdkit.Chem import AllChem, DataStructs

    from pharmatoxai.featurization import smiles_to_mols as _canonical_smiles_to_mols

    mols = [mol for mol in _canonical_smiles_to_mols(smiles) if mol is not None]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits) for m in mols]

    sims = []
    for i in range(len(fps)):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]))

    return np.array(sims)


def _nearest_neighbor_similarity(
    smiles: List[str], radius: int = 2, nbits: int = 2048
) -> np.ndarray:
    """
    Compute the nearest-neighbor Tanimoto similarity for each SMILES string.

    Invalid SMILES receive NaN. For a single valid molecule, the score is NaN.

    Example:
        sims = _nearest_neighbor_similarity(["CCO", "c1ccccc1"])
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs

    n = len(smiles)
    sims = np.full(n, np.nan, dtype=float)

    mols = []
    valid_idx = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mols.append(mol)
        valid_idx.append(i)

    if len(mols) <= 1:
        return sims

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits) for m in mols]

    for i, fp in enumerate(fps):
        row = DataStructs.BulkTanimotoSimilarity(fp, fps)
        row[i] = -1.0
        sims[valid_idx[i]] = float(max(row))

    return sims


def structural_outliers(
    smiles: List[str],
    threshold: float,
    radius: int = 2,
    nbits: int = 2048,
) -> List[str]:
    """
    Identify structural outliers based on nearest-neighbor similarity.

    Args:
        smiles: List of SMILES strings
        threshold: Tanimoto similarity threshold for identifying outliers
        radius: Morgan fingerprint radius
        nbits: Morgan fingerprint length

    Returns:
        List of SMILES strings that are considered structural outliers

    Example:
        outliers = structural_outliers(smiles, threshold=0.2)
    """
    sims = _nearest_neighbor_similarity(smiles, radius=radius, nbits=nbits)
    outlier_mask = np.isnan(sims) | (sims < threshold)
    return [smi for smi, is_outlier in zip(smiles, outlier_mask) if is_outlier]


def structural_outlier_df(
    df: pd.DataFrame,
    threshold: float,
    smiles_col: str = "SMILES",
    radius: int = 2,
    nbits: int = 2048,
    outlier_col: str = "Structural_Outlier",
    score_col: str = "Structural_Outlier_Score",
) -> pd.DataFrame:
    """
    Identify structural outliers in a DataFrame based on a given threshold.

    Args:
        df: DataFrame containing SMILES strings
        threshold: Tanimoto similarity threshold for identifying outliers
        smiles_col: Name of the SMILES column
        radius: Morgan fingerprint radius
        nbits: Morgan fingerprint length
        outlier_col: Output column name for 0/1 outlier flag
        score_col: Output column name for nearest-neighbor similarity score

    Returns:
        DataFrame containing outlier flag and similarity score columns

    Example:
        df_flagged = structural_outlier_df(df, threshold=0.2, smiles_col="SMILES")
    """
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in DataFrame")

    smiles = df[smiles_col].tolist()
    sims = _nearest_neighbor_similarity(smiles, radius=radius, nbits=nbits)
    outlier_mask = np.isnan(sims) | (sims < threshold)

    df[score_col] = sims
    df[outlier_col] = outlier_mask.astype(int)

    return df


# # return an image object of a molecule
# def smiles_to_image(smiles: str):
#     """
#     Convert a SMILES string to a molecular image.
# 
#     Args:
#         smiles: SMILES representation of the molecule
# 
#     Returns:
#         Image object of the molecule
# 
#     """
#     from rdkit import Chem
#     from rdkit.Chem import Draw
# 
#     # Generar objeto RDKit Mol
#     mol = Chem.MolFromSmiles(smiles)
#     if not mol:
#         return None
# 
#     # Retornar imagen PIL directamente
#     return Draw.MolToImage(mol)


# def draw_fingerprint_bit(smiles: str, bit_id: int, radius: int = 2):
#     """
#     Colorea el fragmento responsable de un bit específico en un Morgan Fingerprint.
#     """
# 
#     from rdkit import Chem
#     from rdkit.Chem import AllChem, Draw
# 
#     mol = Chem.MolFromSmiles(smiles)
#     if not mol:
#         return None
# 
#     # Info para recuperar el mapeo de bits a átomos
#     bit_info = {}
#     _ = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, bitInfo=bit_info)
# 
#     if bit_id not in bit_info:
#         # El bit no está presente en la molécula
#         return Draw.MolToImage(mol)
# 
#     # Obtener el primer ejemplo (enlace/átomo central) del bit
#     # bit_info[bit_id] devuelve tuplas (atom_idx, radius)
#     atom_idx, r = bit_info[bit_id][0]
# 
#     # Obtener el entorno del bit
#     if r > 0:
#         env = Chem.FindAtomEnvironmentOfRadiusN(mol, r, atom_idx)
#         amap = {}
#         submol = Chem.PathToSubmol(mol, env, atomMap=amap)
#         atoms_to_highlight = list(amap.keys())
#         bonds_to_highlight = env
#     else:
#         atoms_to_highlight = [atom_idx]
#         bonds_to_highlight = []
# 
#     # Generar la imagen con los highlights
#     return Draw.MolToImage(
#         mol,
#         highlightAtoms=atoms_to_highlight,
#         highlightBonds=bonds_to_highlight,
#         size=(400, 400),
#     )


# ============================================================
# Target Transformation Analysis
# ============================================================

def analyze_target_transformations(
    y: pd.Series,
    transformations: Optional[List[str]] = None,
    auto: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Analyze and select the best target transformation for continuous targets.

    Tests several transformations and evaluates which one yields the most
    normal-like distribution (based on Shapiro-Wilk, Anderson-Darling,
    skewness, and kurtosis).

    Args:
        y: Target variable (pandas Series)
        transformations: Optional list of transformations to test.
        auto: If True, returns only the best fitted transformer.
        verbose: Print summary information if True.

    Returns:
        Dict with:
            - 'recommendation': Best transformation name
            - 'scores': DataFrame with normality metrics
            - 'transformers': Fitted sklearn transformers
            - 'transformed_data': Dict with transformed arrays
        If auto=True, returns only the best fitted transformer.
    """
    from sklearn.preprocessing import (
        PowerTransformer,
        QuantileTransformer,
        FunctionTransformer,
    )
    import warnings
    import numpy as np
    import pandas as pd
    from scipy import stats

    if transformations is None:
        transformations = [
            "none",
            "log1p",
            "sqrt",
            "boxcox",
            "yeojohnson",
            "quantile_normal",
            "quantile_uniform",
        ]

    y_clean = pd.to_numeric(y, errors="coerce").dropna()
    y_clean = y_clean.replace([np.inf, -np.inf], np.nan).dropna()

    if len(y_clean) == 0:
        raise ValueError("Target variable is empty or invalid after cleaning.")

    y_array = y_clean.values.reshape(-1, 1)
    results, transformers, transformed_data = {}, {}, {}

    for trans_name in transformations:
        try:
            if trans_name == "none":
                transformer = FunctionTransformer(func=None)
                y_trans = y_array.copy()

            elif trans_name == "log1p":
                if (y_array < -1).any():
                    y_shifted = y_array - y_array.min() + 1e-6
                    if verbose:
                        print(f"[WARN] log1p: shifting target domain to positive.")
                else:
                    y_shifted = y_array
                transformer = FunctionTransformer(np.log1p, np.expm1)
                y_trans = transformer.fit_transform(y_shifted)

            elif trans_name == "sqrt":
                if (y_array < 0).any():
                    y_shifted = y_array - y_array.min() + 1e-6
                    if verbose:
                        print(f"[WARN] sqrt: shifting target domain to positive.")
                else:
                    y_shifted = y_array
                transformer = FunctionTransformer(np.sqrt, lambda x: x**2)
                y_trans = transformer.fit_transform(y_shifted)

            elif trans_name == "boxcox":
                if (y_array <= 0).any():
                    y_shifted = y_array - y_array.min() + 1e-6
                    if verbose:
                        print(f"[WARN] boxcox: shifting to positive domain.")
                else:
                    y_shifted = y_array
                transformer = PowerTransformer(method="box-cox", standardize=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    y_trans = transformer.fit_transform(y_shifted)

            elif trans_name == "yeojohnson":
                transformer = PowerTransformer(method="yeo-johnson", standardize=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    y_trans = transformer.fit_transform(y_array)

            elif trans_name in ("quantile_normal", "quantile_uniform"):
                output_dist = "normal" if "normal" in trans_name else "uniform"
                transformer = QuantileTransformer(
                    output_distribution=output_dist,
                    n_quantiles=min(len(y_clean), 1000),
                    random_state=42,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    y_trans = transformer.fit_transform(y_array)

            else:
                continue

            y_flat = y_trans.flatten()

            # Failsafe: detect invalids
            if np.isnan(y_flat).any() or np.isinf(y_flat).any():
                if verbose:
                    print(
                        f"[WARN] Transformation '{trans_name}' produced NaN/inf — skipped."
                    )
                continue

            # --- Normality metrics ---
            shapiro_p = np.nan
            if len(y_flat) < 5000:
                _, shapiro_p = stats.shapiro(y_flat)

            anderson_stat = stats.anderson(y_flat, dist="norm").statistic
            skewness = stats.skew(y_flat)
            kurtosis = stats.kurtosis(y_flat)

            score = abs(skewness) + abs(kurtosis) / 3.0 + anderson_stat / 10.0
            if not np.isnan(shapiro_p):
                score -= shapiro_p

            results[trans_name] = {
                "shapiro_p": shapiro_p,
                "anderson_stat": anderson_stat,
                "skewness": skewness,
                "kurtosis": kurtosis,
                "normality_score": score,
            }
            transformers[trans_name] = transformer
            transformed_data[trans_name] = y_flat

        except Exception as e:
            if verbose:
                print(f"[WARN] Transformation '{trans_name}' failed: {e}")
            continue

    if not results:
        raise RuntimeError("No valid transformations applied successfully.")

    scores_df = pd.DataFrame(results).T.sort_values("normality_score")
    best_method = scores_df.index[0]
    best_transformer = transformers[best_method]

    if verbose:
        print("\n=== Target Transformation Analysis ===")
        print(scores_df.round(4))
        print(
            f"\nBest transformation: '{best_method}' (score={scores_df.iloc[0]['normality_score']:.3f})"
        )

    if auto:
        return best_transformer

    return {
        "recommendation": best_method,
        "scores": scores_df,
        "transformers": transformers,
        "transformed_data": transformed_data,
    }


def plot_target_transformations(
    y: pd.Series,
    transformation_results: Optional[Dict[str, Any]] = None,
    transformations: Optional[List[str]] = None,
    figsize: tuple = (15, 10),
    save_path: Optional[str] = None,
) -> None:
    """
    Plot histograms comparing different transformations of the target variable.

    Shows the original distribution and various transformed distributions side by side
    with normality statistics.

    Args:
        y: Target variable (pandas Series)
        transformation_results: Results from analyze_target_transformations()
                               If None, will compute automatically
        transformations: List of specific transformations to plot
                        If None, plots all available from results
        figsize: Figure size (width, height)

    Returns:
        None (displays plot)

    Example:
        >>> results = analyze_target_transformations(df['Activity'])
        >>> plot_target_transformations(df['Activity'], results)
    """
    if transformation_results is None:
        transformation_results = analyze_target_transformations(y, transformations)

    transformed_data = transformation_results["transformed_data"]
    scores = transformation_results["scores"]
    recommendation = transformation_results["recommendation"]

    if transformations is None:
        transformations = list(transformed_data.keys())

    n_trans = len(transformations)
    n_cols = 3
    n_rows = int(np.ceil(n_trans / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_trans > 1 else [axes]

    for idx, trans_name in enumerate(transformations):
        if trans_name not in transformed_data:
            continue

        ax = axes[idx]
        y_transformed = transformed_data[trans_name]

        # Plot histogram with KDE
        ax.hist(y_transformed, bins=30, alpha=0.7, color="steelblue", edgecolor="black")

        # Add title with normality score
        if trans_name in scores.index:
            score_info = scores.loc[trans_name]
            title = f"{trans_name}"
            if trans_name == recommendation:
                title += " ★ RECOMMENDED"
                ax.set_facecolor("#ffffcc")

            subtitle = (
                f"\nSkew: {score_info['skewness']:.3f} | "
                f"Kurt: {score_info['kurtosis']:.3f}"
            )
            if not np.isnan(score_info["shapiro_p"]):
                subtitle += f"\nShapiro p: {score_info['shapiro_p']:.4f}"

            ax.set_title(title + subtitle, fontsize=10, weight="bold")
        else:
            ax.set_title(trans_name)

        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.3)

    # Hide empty subplots
    for idx in range(n_trans, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def recommend_and_transform_target(
    y: pd.Series,
    verbose: bool = True,
) -> Tuple[Any, np.ndarray, Dict[str, Any]]:
    """
    Analyze, recommend, and apply the best transformation for a continuous target.

    This is a convenience function that combines analysis and transformation in one step.

    Args:
        y: Target variable (pandas Series)
        verbose: If True, print recommendation and statistics

    Returns:
        Tuple of:
            - transformer: Fitted sklearn transformer object
            - y_transformed: Transformed target values (1D numpy array)
            - analysis_results: Full analysis results from analyze_target_transformations()

    Example:
        >>> transformer, y_trans, results = recommend_and_transform_target(df['Activity'])
        >>> # Later, to inverse transform predictions:
        >>> y_pred_original = transformer.inverse_transform(y_pred.reshape(-1, 1)).flatten()
    """
    analysis_results = analyze_target_transformations(y)

    recommendation = analysis_results["recommendation"]
    transformer = analysis_results["transformers"][recommendation]
    y_transformed = analysis_results["transformed_data"][recommendation]

    if verbose:
        print(f"Recommended transformation: {recommendation}")
        print("\nNormality scores (lower is better):")
        print(analysis_results["scores"][["skewness", "kurtosis", "normality_score"]])
        print(
            f"\nSelected '{recommendation}' with normality score: "
            f"{analysis_results['scores'].loc[recommendation, 'normality_score']:.4f}"
        )

    return transformer, y_transformed, analysis_results


# ============================================================
# PCA diagnostics
# ============================================================


def plot_pca_variance_explained(
    explained_variance: np.ndarray,
    figsize: tuple = (8, 5),
    cumulative_threshold: float = 0.9,
) -> None:
    """
    Plot individual and cumulative PCA variance explained (scree plot).

    Marks the cumulative variance threshold with a horizontal reference line.

    Parameters:
        explained_variance: Array of explained variance ratios from run_pca().
        figsize: Figure size as (width, height).
        cumulative_threshold: Fraction of variance to mark with a reference line.

    Returns:
        None (displays the plot).

    Example:
        pca_df, ev, _ = run_pca(X, n_components=20)
        plot_pca_variance_explained(ev)
    """
    n = len(explained_variance)
    cumulative = np.cumsum(explained_variance)
    indices = np.arange(1, n + 1)

    fig, ax1 = plt.subplots(figsize=figsize)
    ax1.bar(indices, explained_variance * 100, color="steelblue", alpha=0.7, label="Individual")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance (%)", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.plot(indices, cumulative * 100, color="darkorange", marker="o", markersize=4, label="Cumulative")
    ax2.axhline(
        cumulative_threshold * 100, color="red", linestyle="--", linewidth=1.5,
        label=f"{cumulative_threshold * 100:.0f}% threshold",
    )
    ax2.set_ylabel("Cumulative Variance (%)", color="darkorange")
    ax2.tick_params(axis="y", labelcolor="darkorange")
    ax2.set_ylim(0, 105)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    plt.title("PCA Variance Explained")
    plt.tight_layout()
    plt.show()


# ============================================================
# Chemical space visualization
# ============================================================


def plot_chemical_space_2d(
    emb_df: pd.DataFrame,
    color: Optional[pd.Series] = None,
    label: str = "Target",
    title: str = "Chemical Space",
    figsize: tuple = (8, 7),
) -> None:
    """
    Scatter plot of a 2D chemical space embedding (e.g., UMAP or t-SNE).

    Parameters:
        emb_df: DataFrame with at least two columns representing the 2D embedding
                (e.g., output of chemical_space_embedding() or run_umap()).
        color: Optional Series of values mapped to point color (e.g., activity values).
        label: Color bar label when color is provided.
        title: Plot title.
        figsize: Figure size as (width, height).

    Returns:
        None (displays the plot).

    Example:
        emb = chemical_space_embedding(fp_df, method="umap")
        plot_chemical_space_2d(emb, color=df["Activity"], label="pIC50")
    """
    cols = list(emb_df.columns[:2])

    fig, ax = plt.subplots(figsize=figsize)

    if color is not None:
        sc = ax.scatter(
            emb_df[cols[0]], emb_df[cols[1]],
            c=color.values, cmap="viridis", s=20, alpha=0.7, edgecolor="none",
        )
        plt.colorbar(sc, ax=ax, label=label)
    else:
        ax.scatter(emb_df[cols[0]], emb_df[cols[1]], s=20, alpha=0.7, edgecolor="none")

    ax.set_xlabel(cols[0])
    ax.set_ylabel(cols[1])
    ax.set_title(title)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# Molecular property profiling
# ============================================================


def lipinski_profile(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
) -> pd.DataFrame:
    """
    Compute Lipinski Rule of Five properties for each molecule in a DataFrame.

    For each valid SMILES, calculates molecular weight, LogP, H-bond donors,
    H-bond acceptors, and the total number of Lipinski violations.
    Invalid SMILES receive NaN for all columns.

    Parameters:
        df: DataFrame containing a SMILES column.
        smiles_col: Name of the column with SMILES strings.

    Returns:
        DataFrame indexed like the input with columns:
        MolWt, LogP, NumHDonors, NumHAcceptors, LipinskiViolations.

    Example:
        lp = lipinski_profile(df, smiles_col="SMILES_clean")
        lp.describe()
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, Crippen

    rows = []
    for smi in df[smiles_col]:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            rows.append({
                "MolWt": np.nan,
                "LogP": np.nan,
                "NumHDonors": np.nan,
                "NumHAcceptors": np.nan,
                "LipinskiViolations": np.nan,
            })
            continue
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        violations = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
        rows.append({
            "MolWt": mw,
            "LogP": logp,
            "NumHDonors": hbd,
            "NumHAcceptors": hba,
            "LipinskiViolations": violations,
        })
    return pd.DataFrame(rows, index=df.index)
