from typing import Tuple
import numpy as np
import pandas as pd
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

def scaffold_split(df, mol_col="mol", test_size=0.2, random_state=42):
    """
    Split by Bemis-Murcko scaffolds to reduce scaffold leakage.

    Example:
        train_idx, test_idx, train_df, test_df = scaffold_split(df, mol_col="mol")
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold
    scaffolds = {}
    for idx, mol in zip(df.index, df[mol_col]):
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else "invalid"
        scaffolds.setdefault(s, []).append(idx)

    scaffold_sets = list(scaffolds.values())
    # Shuffle con seed local para reproducibilidad
    rng = np.random.RandomState(random_state)
    rng.shuffle(scaffold_sets)
    scaffold_sets.sort(key=len, reverse=True)

    train_indices, test_indices = [], []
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


# python
def split_dataset(df, target_col, mol_col="mol", method="stratified", test_size=0.2, n_bins=10, random_state=42,
                  target_type="regression") -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Dispatch split strategy by name.

    Example:
        train_idx, test_idx, train_df, test_df = split_dataset(
            df, target_col="Activity", method="scaffold"
        )
    """
    if target_type == "regression":
        methods = {
            "stratified": lambda: stratified_split(df, target_col, test_size, n_bins, random_state),
            "scaffold": lambda: scaffold_split(df, mol_col, test_size, random_state),
            "random": lambda: random_split(df, test_size, random_state)
        }
    elif target_type == "classification":
        # Añadir 'stratified' para clasificación: estratificar directamente sobre las etiquetas
        methods = {
            "stratified": lambda: (
                # 1) eliminar filas sin target
                (lambda df_clean:
                 # 2) hacer train_test_split estratificando por las etiquetas
                 (lambda train_idx, test_idx: _get_return_values(df, train_idx, test_idx))(
                     *train_test_split(df_clean.index, test_size=test_size, stratify=df_clean[target_col],
                                       random_state=random_state)
                 )
                 )(df.dropna(subset=[target_col]))
            ),
            "scaffold": lambda: scaffold_split(df, mol_col, test_size, random_state),
            "random": lambda: random_split(df, test_size, random_state)
        }
    else:
        raise ValueError(f"Tipo de objetivo {target_type} no soportado.")

    if method not in methods:
        raise ValueError(f"Método {method} no soportado.")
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
            except:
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
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import DataStructs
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
