import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.model_selection import train_test_split


def _get_return_values(df, train_idx, test_idx):
    """
    Helper para estandarizar la salida.

    Example:
        train_idx, test_idx, train_df, test_df = _get_return_values(df, train_idx, test_idx)
    """
    return pd.Index(train_idx), pd.Index(test_idx), df.loc[train_idx], df.loc[test_idx]



def stratified_split(df, target_col, test_size=0.2, n_bins=10, random_state=42):
    """
    Split with stratification over binned target values.

    Example:
        train_idx, test_idx, train_df, test_df = stratified_split(df, "Activity")
    """
    df_clean = df.dropna(subset=[target_col])
    y_binned = pd.qcut(df_clean[target_col], q=n_bins, labels=False, duplicates="drop")
    
    train_idx, test_idx = train_test_split(
        df_clean.index, test_size=test_size, stratify=y_binned, random_state=random_state
    )
    return _get_return_values(df, train_idx, test_idx)



def scaffold_split(
    df: pd.DataFrame,
    scaffold_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Split by precomputed Bemis–Murcko scaffolds.

    - No recalcula scaffolds
    - Trata cada scaffold como unidad atómica
    - Prioriza scaffolds grandes en train
    """

    df = df.copy()
    df = df.dropna(subset=[scaffold_col])

    if df.empty:
        raise ValueError("DataFrame vacío luego de filtrar scaffolds.")

    # Agrupar índices por scaffold
    scaffolds = df.groupby(scaffold_col).apply(lambda x: list(x.index)).to_dict()

    scaffold_sets = list(scaffolds.values())

    # Shuffle reproducible
    rng = np.random.RandomState(random_state)
    rng.shuffle(scaffold_sets)

    # Ordenar por tamaño descendente (greedy packing)
    scaffold_sets.sort(key=len, reverse=True)

    train_indices = []
    test_indices = []

    n_train_target = int(len(df) * (1 - test_size))

    for s_set in scaffold_sets:
        if len(train_indices) + len(s_set) <= n_train_target:
            train_indices.extend(s_set)
        else:
            test_indices.extend(s_set)

    return _get_return_values(df, train_indices, test_indices)

def random_split(df, test_size=0.2, random_state=42):
    """
    Random train/test split.

    Example:
        train_idx, test_idx, train_df, test_df = random_split(df, test_size=0.2)
    """
    train_idx, test_idx = train_test_split(df.index, test_size=test_size, random_state=random_state)
    return _get_return_values(df, train_idx, test_idx)


def _get_scaffold(smiles: str) -> str | None:
    if smiles is None:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return None


def check_class_imbalance(y: pd.Series) -> bool:
    """
    Check if a classification target series is imbalanced.

    A binary classification is considered imbalanced if the minority
    class constitutes less than 20% of the total samples.

    Args:
        y (pd.Series): Target variable for classification.

    Returns:
        bool: True if imbalanced, False otherwise.
    """
    import logging
    logger = logging.getLogger(__name__)
    
    value_counts = y.value_counts(normalize=True)
    if len(value_counts) != 2:
        logger.warning("Target variable is not binary.")
        return False

    minority_fraction = value_counts.min()
    is_imbalanced = minority_fraction < 0.2

    if is_imbalanced:
        logger.info(
            f"Class imbalance detected: minority class fraction = {minority_fraction:.2f}"
        )
    else:
        logger.info("No significant class imbalance detected.")

    return is_imbalanced


def scaffold_stratified_split(
    df: pd.DataFrame,
    scaffold_col: str,
    target_col: str,
    test_size: float = 0.2,
    n_bins: int = 10,
    random_state: int = 42,
    agg: str = "median",
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Scaffold-aware stratified split for regression.

    - Los scaffolds no se rompen
    - La estratificación se hace sobre un resumen del target por scaffold
    """
    import pandas as pd
    from typing import Tuple
    from sklearn.model_selection import train_test_split

    df = df.copy()
    df = df.dropna(subset=[scaffold_col, target_col])

    if df.empty:
        raise ValueError("DataFrame vacío luego de filtrar scaffold y target.")

    # Resumen del target por scaffold
    if agg == "median":
        scaffold_y = df.groupby(scaffold_col)[target_col].median()
    elif agg == "mean":
        scaffold_y = df.groupby(scaffold_col)[target_col].mean()
    else:
        raise ValueError("agg debe ser 'median' o 'mean'")

    scaffold_df = scaffold_y.to_frame("y")

    # Binning para estratificación
    scaffold_df["bin"] = pd.qcut(
        scaffold_df["y"],
        q=n_bins,
        duplicates="drop",
    )

    # Split a nivel scaffold
    scaff_train, scaff_test = train_test_split(
        scaffold_df.index,
        test_size=test_size,
        stratify=scaffold_df["bin"],
        random_state=random_state,
    )

    train_idx = df[df[scaffold_col].isin(scaff_train)].index
    test_idx = df[df[scaffold_col].isin(scaff_test)].index

    return _get_return_values(df, train_idx, test_idx)





def scaffold_stratified_classification_split(
    df: pd.DataFrame,
    scaffold_col: str,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Scaffold-aware stratified split for classification.

    - Los scaffolds no se rompen
    - La estratificación se hace por clase mayoritaria del scaffold
    """
    from collections import Counter

    df = df.copy()
    df = df.dropna(subset=[scaffold_col, target_col])

    if df.empty:
        raise ValueError("DataFrame vacío luego de filtrar scaffold y target.")

    # Clase mayoritaria por scaffold
    scaffold_label = df.groupby(scaffold_col)[target_col].apply(
        lambda x: Counter(x).most_common(1)[0][0]
    )

    scaffold_df = scaffold_label.to_frame("label")

    # Protección mínima: cada clase debe aparecer ≥2 veces
    label_counts = scaffold_df["label"].value_counts()
    valid_labels = label_counts[label_counts >= 2].index
    scaffold_df = scaffold_df[scaffold_df["label"].isin(valid_labels)]

    if scaffold_df.empty:
        raise ValueError("No hay scaffolds suficientes por clase para estratificar.")

    scaff_train, scaff_test = train_test_split(
        scaffold_df.index,
        test_size=test_size,
        stratify=scaffold_df["label"],
        random_state=random_state,
    )

    train_idx = df[df[scaffold_col].isin(scaff_train)].index
    test_idx = df[df[scaffold_col].isin(scaff_test)].index

    return _get_return_values(df, train_idx, test_idx)




def split_dataset(
    df: pd.DataFrame,
    target_col: str,
    scaffold_col: str,
    method: str = "stratified",
    test_size: float = 0.2,
    n_bins: int = 10,
    random_state: int = 42,
    target_type: str = "regression",
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Dispatch split strategy by name.

    Args:
        df: DataFrame con los datos.
        target_col: Nombre de la columna objetivo.
        scaffold_col: Nombre de la columna scaffold.
        method: Estrategia de split ('stratified', 'scaffold', 'scaffold_stratified', 'random').
        test_size: Fracción del set de test.
        n_bins: Número de bins para estratificación (solo regresión).
        random_state: Semilla para reproducibilidad.
        target_type: Tipo de objetivo ('regression' o 'classification').
    Returns:
        train_idx, test_idx, train_df, test_df

        
    Example:
        train_idx, test_idx, train_df, test_df = split_dataset(
            df,
            target_col="Activity",
            scaffold_col="Scaffold",
            method="scaffold_stratified",
            target_type="regression",
        )
    """
    import pandas as pd
    from typing import Tuple
    from sklearn.model_selection import train_test_split

    if "scaffold" in method and scaffold_col not in df.columns:
        raise ValueError(
            f"method='{method}' requiere columna scaffold_col='{scaffold_col}'"
        )

    if target_type == "regression":
        methods = {
            "stratified": lambda: stratified_split(
                df, target_col, test_size, n_bins, random_state
            ),
            "scaffold": lambda: scaffold_split(
                df,
                scaffold_col=scaffold_col,
                test_size=test_size,
                random_state=random_state,
            ),
            "scaffold_stratified": lambda: scaffold_stratified_split(
                df,
                scaffold_col=scaffold_col,
                target_col=target_col,
                test_size=test_size,
                n_bins=n_bins,
                random_state=random_state,
            ),
            "random": lambda: random_split(
                df, test_size=test_size, random_state=random_state
            ),
        }

    elif target_type == "classification":
        methods = {
            "stratified": lambda: (
                (
                    lambda df_clean: _get_return_values(
                        df,
                        *train_test_split(
                            df_clean.index,
                            test_size=test_size,
                            stratify=df_clean[target_col],
                            random_state=random_state,
                        ),
                    )
                )(df.dropna(subset=[target_col]))
            ),
            "scaffold": lambda: scaffold_split(
                df,
                scaffold_col=scaffold_col,
                test_size=test_size,
                random_state=random_state,
            ),
            "scaffold_stratified": lambda: scaffold_stratified_classification_split(
                df,
                scaffold_col=scaffold_col,
                target_col=target_col,
                test_size=test_size,
                random_state=random_state,
            ),
            "random": lambda: random_split(
                df, test_size=test_size, random_state=random_state
            ),
        }

    else:
        raise ValueError(f"Tipo de objetivo '{target_type}' no soportado.")

    if method not in methods:
        raise ValueError(f"Método '{method}' no soportado.")

    return methods[method]()


def scaffold_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame, mol_col: str = "mol") -> dict:
    """
    Calcula el solapamiento de scaffolds Bemis-Murcko entre dos sets.

    Example:
        metrics = scaffold_overlap(train_df, test_df, mol_col="mol")
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold
    def get_scaffolds(df):
        s_set = set()
        for mol in df[mol_col]:
            try:
                s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                if s: s_set.add(s)
            except Exception:
                continue
        return s_set

    scaffolds_train = get_scaffolds(train_df)
    scaffolds_test = get_scaffolds(test_df)
    
    intersection = scaffolds_train.intersection(scaffolds_test)
    
    metrics = {
        "n_scaffolds_train": len(scaffolds_train),
        "n_scaffolds_test": len(scaffolds_test),
        "n_overlap": len(intersection),
        "percent_test_leaked": (len(intersection) / len(scaffolds_test) * 100) if scaffolds_test else 0,
        "overlap_scaffolds": list(intersection)
    }
    
    return metrics

def tanimoto_distance(train_df, test_df, mol_col="mol", radius=2, n_bits=2048):
    """
    Calcula la distancia de Tanimoto al vecino más cercano usando la nueva API de RDKit.

    Example:
        distances = tanimoto_distance(train_df, test_df, mol_col="mol")
    """
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    # 1. Instanciar el generador de fingerprints
    # Nota: el parámetro es 'fpSize', no 'nBits' en esta API
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    # 2. Generar los fingerprints (objetos ExplicitBitVect)
    fps_train = [gen.GetFingerprint(m) for m in train_df[mol_col]]
    fps_test = [gen.GetFingerprint(m) for m in test_df[mol_col]]

    min_distances = []

    # 3. Cálculo de distancia (1 - similitud máxima)
    for fp_test in fps_test:
        # BulkTanimotoSimilarity es mucho más rápido que un loop manual
        sims = DataStructs.BulkTanimotoSimilarity(fp_test, fps_train)
        min_distances.append(1 - max(sims))
    
    return np.array(min_distances)

# optimum number of bins for stratification
# Regla de Freedman-DiaconisPara QSAR, donde la distribución de actividad suele ser no normal 
# (muchos inactivos, pocos potentes), la regla de Freedman-Diaconis es superior a la raíz cuadrada 
# porque usa el rango intercuartílico ($IQR$), siendo menos sensible a los outliers.

def optimal_n_bins(y, method="auto", min_samples_per_bin=5, max_bins=10):
    """
    Calcula n_bins para estratificación en QSAR.
    y: array-like con la variable blanco.
    """
    from scipy.stats import iqr
    
    n_samples = len(y)
    
    if isinstance(method, int):
        return method

    if method == "fd":  # Freedman-Diaconis
        h = 2 * iqr(y) / (n_samples ** (1/3))
        # Evitar división por cero si IQR es 0
        n_bins = int(np.ceil((np.max(y) - np.min(y)) / h)) if h > 0 else 4
    elif method == "sqrt":
        n_bins = int(np.sqrt(n_samples))
    elif method == "auto":
        n_bins = n_samples // min_samples_per_bin
    else:
        return 4

    # Clipping final para asegurar viabilidad en stratified splitting
    return max(4, min(n_bins, max_bins))