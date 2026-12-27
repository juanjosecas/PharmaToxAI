import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.model_selection import train_test_split

"""
Random Splitting
Asigna moleculas a train/test de forma aleatoria. Suele ser demasiado optimista. 

Kennard-Stone (KS)
Algoritmo determinista que selecciona muestras para cubrir el espacio de descriptores de forma uniforme.

Scaffold Splitting (Bemis-Murcko)
Agrupa moleculas por su nucleo central (scaffold) y envia todos los compuestos con el mismo 
scaffold al mismo set.

Variantes:
- Standard Scaffold: Basado en el anillo y enlaces entre anillos.
- Generic Scaffold: Convierte todos los atomos a carbono y enlaces a simples para agrupar por topologia.

Impacto: Es el split mas riguroso. Simula el escenario real de descubrir una nueva familia quimica (Lead Discovery).
Se suele creer que un modelo que falla aca es "malo", cuando en realidad solo indica que el modelo no es capaz de saltar de un scaffold a otro (scaffold hopping).

Butina Clustering Splitting
Utiliza el algoritmo de Butina para agrupar moleculas por similitud de huellas dactilares (Tanimoto) y 
luego reparte los clusters. Evita que el modelo se sesgue hacia clusters sobre-representados en el dataset.

Stratified Splitting (Activity-based)
Divide los datos asegurando que la distribucion de la variable dependiente (pIC50, logP, etc.) sea similar 
en train y test. Fundamental en datasets desbalanceados o con pocos compuestos activos. Puede ignorar la diversidad estructural si solo se mira el valor de actividad.
"""


def _get_return_values(df, train_idx, test_idx):
    """
    Helper para estandarizar la salida.

    Example:
        train_idx, test_idx, train_df, test_df = _get_return_values(df, train_idx, test_idx)
    """
    return pd.Index(train_idx), pd.Index(test_idx), df.loc[train_idx], df.loc[test_idx]




def stratified_split(df, target_col, test_size=0.2, n_bins=10, random_state=42):
    """
    Stratified Splitting (Activity-based).

    Divide los datos asegurando que la distribución de la variable dependiente
    (pIC50, logP, actividad, etc.) sea similar entre train y test.
    Fundamental en datasets desbalanceados o con pocos compuestos activos.

    El algoritmo:
    1. Binea los valores de la variable dependiente en n_bins categorías.
    2. Realiza un split estratificado sobre los bins.
    3. Garantiza representación proporcional de cada rango de actividad.

    Limitaciones:
    - Ignora la diversidad estructural si solo se considera el valor de actividad.
    - Puede que moléculas similares queden en ambos sets.
    - Para rigidez, usar scaffold_stratified_split en lugar de esta.

    Args:
        df: DataFrame con los datos.
        target_col: Nombre de la columna con la variable dependiente (regresión).
        test_size: Fracción del dataset destinada a test (default: 0.2).
        n_bins: Número de bins para estratificación (default: 10).
        random_state: Semilla para reproducibilidad (default: 42).

    Returns:
        train_idx, test_idx, train_df, test_df

    Raises:
        ValueError: Si target_col contiene pocos valores únicos para binear.

    Example:
        train_idx, test_idx, train_df, test_df = stratified_split(
            df, target_col='pIC50', test_size=0.2, n_bins=10
        )
    """
    df_clean = df.dropna(subset=[target_col])
    y_binned = pd.qcut(df_clean[target_col], q=n_bins, labels=False, duplicates="drop")
    
    train_idx, test_idx = train_test_split(
        df_clean.index, test_size=test_size, stratify=y_binned, random_state=random_state
    )
    return _get_return_values(df, train_idx, test_idx)



def scaffold_group_keys(
    df: pd.DataFrame,
    scaffold_col: str,
    smiles_col: str | None = None,
    *,
    acyclic_similarity_threshold: float = 0.8,
) -> pd.Series:
    """Build leak-resistant groups for cyclic and acyclic molecules.

    Cyclic molecules share a group when their Bemis-Murcko scaffolds match.
    Ringless molecules are clustered by Morgan fingerprint Tanimoto similarity:
    connected components at the specified threshold form indivisible groups.
    All rows are retained. Unresolved scaffolds require valid SMILES.
    The O(n_acyclic**2) similarity search is intended for moderate datasets.
    """
    if scaffold_col not in df.columns:
        raise ValueError(f"Missing scaffold column: {scaffold_col}")
    if not df.index.is_unique:
        raise ValueError("scaffold_group_keys requires a unique DataFrame index.")
    if not 0 < acyclic_similarity_threshold <= 1:
        raise ValueError("acyclic_similarity_threshold must be in (0, 1].")

    values = df[scaffold_col]
    missing = values.isna() | values.astype("string").str.strip().fillna("").eq("")
    if missing.any() and (smiles_col is None or smiles_col not in df.columns):
        raise ValueError(
            "Missing/empty Bemis-Murcko scaffolds require smiles_col; "
            "acyclic compounds cannot be distinguished using an empty scaffold."
        )

    groups = pd.Series(index=df.index, dtype=object, name="scaffold_group")
    valid = ~missing
    groups.loc[valid] = "BM:" + values.loc[valid].astype(str)

    if not missing.any():
        return groups

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    acyclic_idx, acyclic_mols = [], []
    for idx in df.index[missing]:
        smiles = df.at[idx, smiles_col]
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
        if mol is None:
            raise ValueError(f"Invalid or missing SMILES at index {idx!r}; cannot infer scaffold.")
        computed = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if computed:
            # A missing precomputed scaffold for a cyclic molecule is recoverable.
            groups.at[idx] = "BM:" + computed
        else:
            acyclic_idx.append(idx)
            acyclic_mols.append(mol)

    if acyclic_mols:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps = [generator.GetFingerprint(mol) for mol in acyclic_mols]
        n = len(fps)
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        # Connected components prevent above-threshold acyclic analogues
        # from appearing on opposite sides of a split.
        for i in range(n):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            for j, similarity in enumerate(sims):
                if similarity >= acyclic_similarity_threshold:
                    a, b = root(i), root(j)
                    if a != b:
                        parent[max(a, b)] = min(a, b)

        for i, idx in enumerate(acyclic_idx):
            groups.at[idx] = f"ACYCLIC:{acyclic_idx[root(i)]}"

    return groups


def scaffold_split(
    df: pd.DataFrame,
    scaffold_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
    *,
    smiles_col: str | None = None,
    acyclic_similarity_threshold: float = 0.8,
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """Split complete data without Bemis-Murcko or acyclic analogue leakage.

    Missing or empty scaffolds are recovered from smiles_col. Cyclic compounds
    use their computed Murcko scaffold; acyclic compounds form fingerprint
    similarity groups. No compound is silently removed. The test fraction
    is approximate because no chemical group may be divided.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1).")
    keys = scaffold_group_keys(
        df, scaffold_col, smiles_col=smiles_col,
        acyclic_similarity_threshold=acyclic_similarity_threshold,
    )
    scaffold_sets = [list(indices) for indices in keys.groupby(keys, sort=False).groups.values()]
    if len(scaffold_sets) < 2:
        raise ValueError("At least two independent scaffold/acyclic groups are required.")

    rng = np.random.RandomState(random_state)
    rng.shuffle(scaffold_sets)
    scaffold_sets.sort(key=len, reverse=True)

    train_indices, test_indices = [], []
    n_train_target = int(len(df) * (1 - test_size))
    for group in scaffold_sets:
        if len(train_indices) + len(group) <= n_train_target:
            train_indices.extend(group)
        else:
            test_indices.extend(group)

    if not train_indices or not test_indices:
        raise ValueError(
            "Scaffold groups cannot form nonempty train/test partitions; "
            "revise test_size or review the dominant group."
        )
    return _get_return_values(df, train_indices, test_indices)


def generic_scaffold_split(
    df: pd.DataFrame,
    smiles_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Generic Scaffold Splitting.

    Variante del scaffold splitting que utiliza solo la topología molecular.
    Convierte todos los átomos a carbono y enlaces a simples, preservando
    solo la estructura del anillo.

    Es más conservador que el scaffold estándar: agrupa moléculas similares
    topológicamente pero con química diferente (heteroátomos, tipos de enlace).
    Útil cuando se quiere agrupar por "forma" molecular en lugar de química específica.

    El algoritmo:
    1. Calcula scaffolds genéricos (topología) para cada molécula.
    2. Agrupa moléculas por scaffold genérico.
    3. Asigna clusters completos a train/test usando greedy packing.

    Args:
        df: DataFrame con los datos.
        smiles_col: Nombre de la columna con SMILES.
        test_size: Fracción del dataset destinada a test (default: 0.2).
        random_state: Semilla para reproducibilidad (default: 42).

    Returns:
        train_idx, test_idx, train_df, test_df

    Raises:
        ValueError: Si todos los SMILES son inválidos.

    Example:
        train_idx, test_idx, train_df, test_df = generic_scaffold_split(
            df, smiles_col='SMILES', test_size=0.2
        )
    """
    df = df.copy()
    df = df.dropna(subset=[smiles_col])

    if df.empty:
        raise ValueError(f"Todos los SMILES en '{smiles_col}' son None/NaN.")

    # Calcular scaffolds genéricos
    df["_generic_scaffold_temp"] = df[smiles_col].apply(_get_generic_scaffold)

    # Filtrar moléculas con scaffolds válidos
    df_valid = df[df["_generic_scaffold_temp"].notna()].copy()

    if df_valid.empty:
        raise ValueError(f"No se generaron scaffolds genéricos válidos desde '{smiles_col}'.")

    # Agrupar índices por scaffold genérico
    scaffolds = df_valid.groupby("_generic_scaffold_temp").apply(lambda x: list(x.index)).to_dict()
    scaffold_sets = list(scaffolds.values())

    # Shuffle reproducible
    rng = np.random.RandomState(random_state)
    rng.shuffle(scaffold_sets)

    # Ordenar por tamaño descendente (greedy packing)
    scaffold_sets.sort(key=len, reverse=True)

    train_indices = []
    test_indices = []

    n_train_target = int(len(df_valid) * (1 - test_size))

    for s_set in scaffold_sets:
        if len(train_indices) + len(s_set) <= n_train_target:
            train_indices.extend(s_set)
        else:
            test_indices.extend(s_set)

    return _get_return_values(df, train_indices, test_indices)


def random_split(df, test_size=0.2, random_state=42):
    """
    Random train/test split.

    Asigna moléculas a train/test de forma completamente aleatoria.
    Proporciona una línea base rápida pero suele ser demasiado optimista,
    ya que no garantiza diversidad estructural ni en el espacio de descriptores.

    Args:
        df: DataFrame con los datos.
        test_size: Fracción del dataset destinada a test (default: 0.2).
        random_state: Semilla para reproducibilidad (default: 42).

    Returns:
        train_idx, test_idx, train_df, test_df

    Example:
        train_idx, test_idx, train_df, test_df = random_split(df, test_size=0.2, random_state=42)
    """
    train_idx, test_idx = train_test_split(df.index, test_size=test_size, random_state=random_state)
    return _get_return_values(df, train_idx, test_idx)


def kennard_stone_split(
    df: pd.DataFrame,
    descriptor_cols: list,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Kennard-Stone (KS) deterministic splitting.

    Algoritmo determinista que selecciona muestras para cubrir el espacio de descriptores
    de forma uniforme. Garantiza que el conjunto de test sea representativo del espacio
    químico total. Es especialmente útil para asegurar cobertura del dominio de aplicabilidad.

    El algoritmo:
    1. Selecciona el primer punto como el más cercano al centroide del espacio.
    2. Itera: selecciona el punto que maximiza la distancia mínima al conjunto ya seleccionado.
    3. Continúa hasta alcanzar el tamaño deseado de test.

    Args:
        df: DataFrame con los datos.
        descriptor_cols: Lista de nombres de columnas con descriptores numéricos.
        test_size: Fracción del dataset destinada a test (default: 0.2).
        random_state: Semilla para reproducibilidad (default: 42).

    Returns:
        train_idx, test_idx, train_df, test_df

    Raises:
        ValueError: Si descriptor_cols está vacío o contiene columnas con NaN.

    Example:
        train_idx, test_idx, train_df, test_df = kennard_stone_split(
            df, descriptor_cols=['desc1', 'desc2', 'desc3'], test_size=0.2
        )
    """
    if not descriptor_cols:
        raise ValueError("descriptor_cols no puede estar vacío.")

    df = df.copy()
    X = df[descriptor_cols].values

    if np.any(np.isnan(X)):
        raise ValueError(
            f"descriptor_cols contiene NaN. Imputa o filtra antes de usar Kennard-Stone."
        )

    n_test = int(len(df) * test_size)
    n_samples = len(df)
    index_labels = df.index.to_numpy()

    # Normalizar descriptores (distance es sensible a escala)
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Centroide del espacio de descriptores
    center = X_scaled.mean(axis=0)

    # Distancia Euclidiana al centroide
    distances_to_center = np.linalg.norm(X_scaled - center, axis=1)

    # 1. Seleccionar el punto más cercano al centroide (para comenzar el algoritmo)
    selected = [np.argmin(distances_to_center)]
    unselected = set(range(n_samples)) - set(selected)

    # 2. Seleccionar iterativamente puntos que maximizan distancia mínima al set seleccionado
    while len(selected) < n_test:
        max_min_dist = -1
        best_idx = None

        for idx in unselected:
            # Distancia mínima a cualquier punto ya seleccionado
            min_dist = np.min(np.linalg.norm(X_scaled[selected] - X_scaled[idx], axis=1))
            if min_dist > max_min_dist:
                max_min_dist = min_dist
                best_idx = idx

        selected.append(best_idx)
        unselected.remove(best_idx)

    test_indices = index_labels[np.array(selected)]
    train_indices = index_labels[np.array(list(unselected))]

    return _get_return_values(df, train_indices, test_indices)


def butina_clustering_split(
    df: pd.DataFrame,
    smiles_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
    radius: int = 2,
    n_bits: int = 2048,
    distance_cutoff: float = 0.3,
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Butina clustering-based split.

    Utiliza el algoritmo de clustering de Butina para agrupar moléculas por similitud
    de huellas dactilares (Tanimoto) y luego distribuye los clusters entre train/test.
    Evita que el modelo se sesgue hacia clusters sobre-representados en el dataset.

    El algoritmo:
    1. Calcula fingerprints Morgan para todas las moléculas.
    2. Agrupa moléculas en clusters basado en similitud Tanimoto y distancia_cutoff.
    3. Asigna clusters completos a train/test para evitar fuga de similitud.

    Args:
        df: DataFrame con los datos.
        smiles_col: Nombre de la columna con SMILES.
        test_size: Fracción del dataset destinada a test (default: 0.2).
        random_state: Semilla para reproducibilidad (default: 42).
        radius: Radio del fingerprint Morgan (default: 2).
        n_bits: Número de bits del fingerprint (default: 2048).
        distance_cutoff: Umbral de disimilitud Tanimoto para clustering (default: 0.3).

    Returns:
        train_idx, test_idx, train_df, test_df

    Raises:
        ValueError: Si SMILES_col contiene moléculas inválidas o None.

    Example:
        train_idx, test_idx, train_df, test_df = butina_clustering_split(
            df, smiles_col='SMILES', test_size=0.2
        )
    """
    from rdkit import Chem
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina

    df = df.copy()
    df = df.dropna(subset=[smiles_col])

    if df.empty:
        raise ValueError(f"Todos los SMILES en '{smiles_col}' son inválidos o None.")

    # Generar fingerprints
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = []
    valid_indices = []

    for idx, smiles in df[smiles_col].items():
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            fp = gen.GetFingerprint(mol)
            fps.append(fp)
            valid_indices.append(idx)

    if not fps:
        raise ValueError(f"No se generaron fingerprints válidos desde '{smiles_col}'.")

    # Distancias condensadas para Butina (1 - similitud Tanimoto)
    n_mols = len(fps)
    dists = []
    for i in range(1, n_mols):
        similarities = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend((1.0 - sim) for sim in similarities)

    # Clustering Butina real de RDKit
    clusters = Butina.ClusterData(
        dists,
        n_mols,
        distance_cutoff,
        isDistData=True,
    )
    cluster_sets = [
        [valid_indices[mol_idx] for mol_idx in cluster]
        for cluster in clusters
    ]

    # Shuffle clusters reproducible
    rng = np.random.RandomState(random_state)
    rng.shuffle(cluster_sets)

    # Greedy packing: asignar clusters enteros a train/test
    train_indices = []
    test_indices = []
    n_train_target = int(len(df) * (1 - test_size))

    for cluster_samples in cluster_sets:
        if len(train_indices) + len(cluster_samples) <= n_train_target:
            train_indices.extend(cluster_samples)
        else:
            test_indices.extend(cluster_samples)

    return _get_return_values(df, train_indices, test_indices)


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


def _get_generic_scaffold(smiles: str) -> str | None:
    """
    Obtiene el scaffold genérico (topología) de una molécula.

    Convierte todos los átomos a carbono y enlaces a simples, preservando solo
    la topología del anillo. Más conservador que el scaffold estándar.

    Args:
        smiles: SMILES de la molécula.

    Returns:
        SMILES del scaffold genérico, o None si la molécula es inválida.
    """
    if smiles is None:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        generic_scaffold = MurckoScaffold.MurckoScaffoldSmilesFromSmiles(smiles, includeChirality=False)
        # Convertir todos los átomos a C y Enlaces a simples
        generic_mol = Chem.MolFromSmiles(generic_scaffold)
        if generic_mol is None:
            return None
        for atom in generic_mol.GetAtoms():
            atom.SetAtomicNum(6)  # Carbono
            atom.SetFormalCharge(0)
        for bond in generic_mol.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
        return Chem.MolToSmiles(generic_mol)
    except Exception:
        return None


def check_class_imbalance(y: pd.Series, minority_threshold: float = 0.2) -> bool:
    """
    Detecta desbalance de clases en clasificación binaria.

    Una clasificación binaria se considera desbalanceada si la clase minoritaria
    constituye menos del 20% del total de muestras. Útil para decidir qué estrategia
    de splitting usar (stratified vs scaffold).

    Args:
        y: Serie con valores de clase para clasificación (debe ser binaria).
        minority_threshold: Umbral para considerar una clase como minoritaria (default: 0.2).

    Returns:
        bool: True si está desbalanceada, False en caso contrario.

    Example:
        imbalanced = check_class_imbalance(df['Activity'])
        if imbalanced:
            print("Usar stratified_split o scaffold_stratified_split")
    """
    import logging
    logger = logging.getLogger(__name__)
    
    value_counts = y.value_counts(normalize=True)
    if len(value_counts) != 2:
        logger.warning("Target variable is not binary.")
        return False

    minority_fraction = value_counts.min()
    is_imbalanced = minority_fraction < minority_threshold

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

    Combina rigor scaffold (no rompimiento de familias químicas) con estratificación
    por actividad. Los scaffolds se respetan completamente (no se dividen), pero
    la distribución de valores de actividad se balancea.

    El algoritmo:
    1. Resumen del target (actividad) por scaffold usando media o mediana.
    2. Binea los valores resumidos para crear strata.
    3. Split estratificado a nivel de scaffold.
    4. Asigna todos los compuestos de un scaffold al mismo set.

    Útil para:
    - Datasets de regresión con química definida (scaffolds claros).
    - Evitar tanto fuga de similitud como desbalance de actividad.

    Args:
        df: DataFrame con los datos.
        scaffold_col: Nombre de la columna precomputada con scaffolds.
        target_col: Nombre de la columna con la variable dependiente (regresión).
        test_size: Fracción del dataset destinada a test (default: 0.2).
        n_bins: Número de bins para estratificación (default: 10).
        random_state: Semilla para reproducibilidad (default: 42).
        agg: Función de agregación ('median' o 'mean') para resumir actividad por scaffold.

    Returns:
        train_idx, test_idx, train_df, test_df

    Raises:
        ValueError: Si scaffold_col o target_col contienen todos None/NaN.

    Example:
        train_idx, test_idx, train_df, test_df = scaffold_stratified_split(
            df, scaffold_col='Scaffold_BM', target_col='pIC50', test_size=0.2
        )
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

    Combina rigor scaffold con estratificación por clase. Los scaffolds se respetan
    completamente (no se dividen), pero la distribución de clases se balancea.

    El algoritmo:
    1. Asigna a cada scaffold la clase mayoritaria dentro de ese grupo.
    2. Split estratificado a nivel de scaffold por clase mayoritaria.
    3. Garantiza que ambos sets tienen distribución de clases similar.
    4. Protección: scaffolds con menos de 2 ejemplos se descartan.

    Útil para:
    - Datasets de clasificación con química definida (scaffolds claros).
    - Prevenir tanto data leakage como desbalance de clases.
    - Evitar "oracle" accidental (moléculas casi idénticas en train y test).

    Args:
        df: DataFrame con los datos.
        scaffold_col: Nombre de la columna precomputada con scaffolds.
        target_col: Nombre de la columna con la clase (clasificación).
        test_size: Fracción del dataset destinada a test (default: 0.2).
        random_state: Semilla para reproducibilidad (default: 42).

    Returns:
        train_idx, test_idx, train_df, test_df

    Raises:
        ValueError: Si no hay scaffolds suficientes por clase para estratificar.

    Example:
        train_idx, test_idx, train_df, test_df = scaffold_stratified_classification_split(
            df, scaffold_col='Scaffold_BM', target_col='Activity_Class', test_size=0.2
        )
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
    scaffold_col: str = None,
    smiles_col: str = None,
    descriptor_cols: list = None,
    method: str = "stratified", # 'random', 'stratified', 'scaffold', 'generic_scaffold', 'scaffold_stratified', 'kennard_stone', 'butina_clustering'
    test_size: float = 0.2,
    n_bins: int = 10,
    random_state: int = 42,
    target_type: str = "regression",
) -> Tuple[pd.Index, pd.Index, pd.DataFrame, pd.DataFrame]:
    """
    Dispatch split strategy by name.

    Proporciona acceso a múltiples estrategias de división de datos, cada una con
    diferentes trade-offs entre rigor químico, balance de actividad, y cobertura
    del espacio de descriptores.

    MÉTODOS DISPONIBLES:
    
    - 'random': División completamente aleatoria (baseline, optimista).
    - 'stratified': Estratificación por actividad (regresión) o clase (clasificación).
    - 'scaffold' o 'scaffold_bemis_murcko': Grouping por scaffold estándar (máximo rigor).
    - 'generic_scaffold': Grouping por topología (scaffold genérico).
    - 'scaffold_stratified': Scaffold + estratificación por actividad.
    - 'kennard_stone': Selección determinista para cobertura uniforme del espacio.
    - 'butina_clustering': Clustering por similitud, luego asignación de clusters.

    El mejor método para aprobación regulatoria por EMA, FDA, OECD suele ser el scaffold splitting 
    (scaffold o scaffold_stratified) debido a su rigor químico. Sin embargo, la elección 
    depende del contexto específico del proyecto y los objetivos de modelado.

    MATRIZ DE DECISIÓN:

    | Caso de uso | Método recomendado | Por qué |
    |---|---|---|
    | Baseline rápido | random | Línea base simple |
    | Dataset equilibrado | scaffold | Máximo rigor chemical |
    | Dataset desbalanceado | scaffold_stratified | Rigor + balance |
    | Actividad variable | stratified | Balance de actividad |
    | Espacio uniforme | kennard_stone | Cobertura del dominio |
    | Moléculas similares | butina_clustering | Evita sesgo de clusters |
    | Solo topología | generic_scaffold | Grouping menos riguroso |

    Args:
        df: DataFrame con los datos.
        target_col: Nombre de la columna objetivo.
        scaffold_col: Nombre de la columna con scaffolds precomputados (requerido para 'scaffold*').
        smiles_col: Nombre de la columna con SMILES (requerido para 'generic_scaffold' o 'butina_clustering').
        descriptor_cols: Lista de nombres de columnas con descriptores (requerido para 'kennard_stone').
        method: Estrategia de split ('random', 'stratified', 'scaffold', 'generic_scaffold',
                'scaffold_stratified', 'kennard_stone', 'butina_clustering').
        test_size: Fracción del dataset destinada a test (default: 0.2).
        n_bins: Número de bins para estratificación en regresión (default: 10).
        random_state: Semilla para reproducibilidad (default: 42).
        target_type: Tipo de objetivo ('regression' o 'classification').

    Returns:
        train_idx, test_idx, train_df, test_df

    Raises:
        ValueError: Si se requieren parámetros específicos no proporcionados.

    Example:
        # Scaffold splitting para regresión
        train_idx, test_idx, train_df, test_df = split_dataset(
            df,
            target_col="Activity",
            scaffold_col="Scaffold",
            method="scaffold_stratified",
            target_type="regression",
        )

        # Kennard-Stone para cobertura uniforme
        train_idx, test_idx, train_df, test_df = split_dataset(
            df,
            target_col="pIC50",
            descriptor_cols=["desc1", "desc2", "desc3"],
            method="kennard_stone",
        )

        # Butina clustering para evitar sesgos
        train_idx, test_idx, train_df, test_df = split_dataset(
            df,
            target_col="Activity",
            smiles_col="SMILES",
            method="butina_clustering",
        )
    """
    import pandas as pd
    from typing import Tuple
    from sklearn.model_selection import train_test_split

    # Validar método
    valid_methods = {
        "random",
        "stratified",
        "scaffold",
        "scaffold_bemis_murcko",
        "generic_scaffold",
        "scaffold_stratified",
        "kennard_stone",
        "butina_clustering",
    }
    
    if method not in valid_methods:
        raise ValueError(
            f"Método '{method}' no soportado. Opciones: {valid_methods}"
        )

    # Scaffold-based methods
    if "scaffold" in method and method not in {"generic_scaffold", "butina_clustering"}:
        if scaffold_col is None or scaffold_col not in df.columns:
            raise ValueError(
                f"method='{method}' requiere parámetro scaffold_col válido."
            )

    # Descriptor-based method
    if method == "kennard_stone":
        if descriptor_cols is None or not descriptor_cols:
            raise ValueError(
                "method='kennard_stone' requiere parámetro descriptor_cols."
            )
        if not all(col in df.columns for col in descriptor_cols):
            raise ValueError(
                f"descriptor_cols contiene columnas que no existen en df: {descriptor_cols}"
            )

    # SMILES-based methods
    if method in {"generic_scaffold", "butina_clustering"}:
        if smiles_col is None or smiles_col not in df.columns:
            raise ValueError(
                f"method='{method}' requiere parámetro smiles_col válido."
            )

    # Dispatch por método
    if method == "random":
        return random_split(df, test_size=test_size, random_state=random_state)

    elif method == "kennard_stone":
        return kennard_stone_split(
            df, descriptor_cols=descriptor_cols, test_size=test_size, random_state=random_state
        )

    elif method == "butina_clustering":
        return butina_clustering_split(
            df, smiles_col=smiles_col, test_size=test_size, random_state=random_state
        )

    elif method == "generic_scaffold":
        return generic_scaffold_split(
            df, smiles_col=smiles_col, test_size=test_size, random_state=random_state
        )

    elif method in {"scaffold", "scaffold_bemis_murcko"}:
        return scaffold_split(
            df, scaffold_col=scaffold_col, test_size=test_size, random_state=random_state,
            smiles_col=smiles_col,
        )

    elif method == "scaffold_stratified":
        if target_type == "regression":
            return scaffold_stratified_split(
                df,
                scaffold_col=scaffold_col,
                target_col=target_col,
                test_size=test_size,
                n_bins=n_bins,
                random_state=random_state,
            )
        elif target_type == "classification":
            return scaffold_stratified_classification_split(
                df,
                scaffold_col=scaffold_col,
                target_col=target_col,
                test_size=test_size,
                random_state=random_state,
            )
        else:
            raise ValueError(f"target_type '{target_type}' no soportado.")

    elif method == "stratified":
        if target_type == "regression":
            return stratified_split(
                df, target_col, test_size, n_bins, random_state
            )
        elif target_type == "classification":
            df_clean = df.dropna(subset=[target_col])
            train_idx, test_idx = train_test_split(
                df_clean.index,
                test_size=test_size,
                stratify=df_clean[target_col],
                random_state=random_state,
            )
            return _get_return_values(df, train_idx, test_idx)
        else:
            raise ValueError(f"target_type '{target_type}' no soportado.")



def scaffold_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame, mol_col: str = "mol") -> dict:
    """
    Analiza el solapamiento de scaffolds Bemis-Murcko entre train y test.

    Calcula el porcentaje de scaffolds en test que también aparecen en train,
    indicando posible fuga de información. Para un buen split, este valor
    debe ser bajo (idealmente 0-20%).

    Args:
        train_df: DataFrame de entrenamiento con moléculas RDKit.
        test_df: DataFrame de test con moléculas RDKit.
        mol_col: Nombre de la columna con objetos mol de RDKit (default: 'mol').

    Returns:
        Dict con métricas:
        - n_scaffolds_train: Número de scaffolds únicos en train.
        - n_scaffolds_test: Número de scaffolds únicos en test.
        - n_overlap: Número de scaffolds en común.
        - percent_test_leaked: Porcentaje de test con scaffold en train (0-100).
        - overlap_scaffolds: Lista de scaffolds en común.

    Example:
        metrics = scaffold_overlap(train_df, test_df, mol_col='mol')
        print(f"Leakage: {metrics['percent_test_leaked']:.1f}%")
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
    Calcula la distancia de Tanimoto al vecino más cercano en train para cada muestra en test.

    Mide qué tan "lejos" está cada molécula de test del conjunto de entrenamiento
    en términos de similitud estructural. Valores altos indican muestras potencialmente
    fuera del dominio de aplicabilidad (AD).

    Args:
        train_df: DataFrame de entrenamiento con moléculas RDKit.
        test_df: DataFrame de test con moléculas RDKit.
        mol_col: Nombre de la columna con objetos mol de RDKit (default: 'mol').
        radius: Radio del fingerprint Morgan (default: 2).
        n_bits: Número de bits del fingerprint (default: 2048).

    Returns:
        Array de distancias Tanimoto (0-1) al vecino más cercano en train.
        Valores cerca de 0 = similares al training.
        Valores cerca de 1 = distintos del training (potencial AD issue).

    Example:
        distances = tanimoto_distance(train_df, test_df, mol_col="mol")
        print(f"Media distancia: {distances.mean():.3f}")
        print(f"% fuera de AD (dist > 0.5): {(distances > 0.5).mean() * 100:.1f}%")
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
    Calcula el número óptimo de bins para estratificación en QSAR.

    Selecciona automáticamente el número de bins basado en el método especificado.
    La regla de Freedman-Diaconis (FD) es superior a la raíz cuadrada para QSAR,
    donde la distribución de actividad es típicamente no normal (muchos inactivos,
    pocos potentes) y sensible a outliers.

    Args:
        y: Array-like con la variable blanco (debe ser numérica para regresión).
        method: Método para calcular bins ('fd' = Freedman-Diaconis, 'sqrt',
                'auto', o int específico).
                - 'fd': Usa rango intercuartílico, robusto frente a outliers.
                - 'sqrt': √n, método simple.
                - 'auto': n_samples / min_samples_per_bin.
                (default: 'auto').
        min_samples_per_bin: Mínimo de muestras por bin en método 'auto' (default: 5).
        max_bins: Máximo de bins permitido (default: 10).

    Returns:
        int: Número óptimo de bins, acotado a [4, max_bins].

    Example:
        n_bins = optimal_n_bins(df['pIC50'], method='fd')
        train_idx, test_idx, _, _ = stratified_split(
            df, 'pIC50', n_bins=n_bins
        )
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


def annotate_activity_cliff_pair_splits(
    pairs_df: pd.DataFrame,
    train_compound_ids,
    test_compound_ids,
    compound_id_1_col: str = "compound_id_1",
    compound_id_2_col: str = "compound_id_2",
    mmp_core_col: str = "mmp_core",
) -> pd.DataFrame:
    """Annotate activity-cliff pairs as Mtrain, Minter, Mtest, and Mcores.

    Args:
        pairs_df: Pair table containing two compound identifier columns.
        train_compound_ids: Identifiers assigned to training.
        test_compound_ids: Identifiers assigned to test.
        compound_id_1_col: First pair identifier column.
        compound_id_2_col: Second pair identifier column.
        mmp_core_col: Optional matched-pair core column used for Mcores.

    Returns:
        Copy of the pair table with mutually exclusive ``pair_split`` labels
        and a Boolean ``is_mcores`` column.
    """
    required = {compound_id_1_col, compound_id_2_col}
    missing = required.difference(pairs_df.columns)
    if missing:
        raise ValueError(f"Missing pair identifier columns: {sorted(missing)}")

    train_ids = set(train_compound_ids)
    test_ids = set(test_compound_ids)
    overlap = train_ids.intersection(test_ids)
    if overlap:
        preview = sorted(map(str, overlap))[:5]
        raise ValueError(f"Train and test compound identifiers overlap: {preview}")

    annotated = pairs_df.copy()
    id_1 = annotated[compound_id_1_col]
    id_2 = annotated[compound_id_2_col]
    in_train_1 = id_1.isin(train_ids)
    in_train_2 = id_2.isin(train_ids)
    in_test_1 = id_1.isin(test_ids)
    in_test_2 = id_2.isin(test_ids)
    unknown = ~(in_train_1 | in_test_1) | ~(in_train_2 | in_test_2)
    if unknown.any():
        raise ValueError("Every pair identifier must belong to exactly one of train or test.")

    annotated["pair_split"] = np.select(
        [in_train_1 & in_train_2, in_test_1 & in_test_2],
        ["Mtrain", "Mtest"],
        default="Minter",
    )
    annotated["is_mcores"] = False
    if mmp_core_col in annotated.columns:
        seen_core_mask = annotated["pair_split"].isin(["Mtrain", "Minter"])
        seen_cores = set(annotated.loc[seen_core_mask, mmp_core_col].dropna())
        annotated["is_mcores"] = (
            annotated["pair_split"].eq("Mtest")
            & annotated[mmp_core_col].notna()
            & ~annotated[mmp_core_col].isin(seen_cores)
        )
    return annotated


def activity_cliff_split_diagnostics(
    compounds_df: pd.DataFrame,
    annotated_pairs_df: pd.DataFrame,
    train_compound_ids,
    test_compound_ids,
    compound_id_col: str = "compound_id",
    smiles_col: str = "canonical_isomeric_smiles",
    scaffold_col: str = "scaffold_smiles",
    radius: int = 2,
    n_bits: int = 2048,
) -> dict:
    """Calculate non-label and cliff-prevalence diagnostics for a train/test split.

    Args:
        compounds_df: Compound summary with identifiers and structures.
        annotated_pairs_df: Pair table annotated by ``annotate_activity_cliff_pair_splits``.
        train_compound_ids: Training identifiers.
        test_compound_ids: Test identifiers.
        compound_id_col: Compound identifier column.
        smiles_col: Isomeric SMILES column.
        scaffold_col: Bemis-Murcko scaffold column.
        radius: Morgan radius for nearest-neighbor similarity.
        n_bits: Morgan fingerprint size.

    Returns:
        Dictionary with coverage, scaffold, MMP-core, and cliff prevalence diagnostics.
    """
    from rdkit import Chem

    required = {compound_id_col, smiles_col}
    if missing := required.difference(compounds_df.columns):
        raise ValueError(f"Missing compound diagnostic columns: {sorted(missing)}")
    train_ids = set(train_compound_ids)
    test_ids = set(test_compound_ids)
    if train_ids.intersection(test_ids):
        raise ValueError("Train and test compound identifiers must be disjoint.")

    compounds = compounds_df.copy()
    train = compounds[compounds[compound_id_col].isin(train_ids)].copy()
    test = compounds[compounds[compound_id_col].isin(test_ids)].copy()
    if train.empty or test.empty:
        raise ValueError("Both train and test must contain at least one compound.")
    train["_diagnostic_mol"] = train[smiles_col].map(Chem.MolFromSmiles)
    test["_diagnostic_mol"] = test[smiles_col].map(Chem.MolFromSmiles)
    if train["_diagnostic_mol"].isna().any() or test["_diagnostic_mol"].isna().any():
        raise ValueError("All diagnostic SMILES must be valid.")
    distances = tanimoto_distance(
        train,
        test,
        mol_col="_diagnostic_mol",
        radius=radius,
        n_bits=n_bits,
    )

    train_pairs = annotated_pairs_df[annotated_pairs_df["pair_split"] == "Mtrain"]
    test_pairs = annotated_pairs_df[annotated_pairs_df["pair_split"] == "Mtest"]

    def prevalence(pairs: pd.DataFrame) -> float:
        return float(pairs["is_cliff"].astype(bool).mean()) if len(pairs) else np.nan

    train_prevalence = prevalence(train_pairs)
    test_prevalence = prevalence(test_pairs)
    if scaffold_col in compounds:
        train_scaffolds = set(train[scaffold_col].dropna())
        test_scaffolds = test[scaffold_col].dropna()
        unseen_scaffold_fraction = float((~test_scaffolds.isin(train_scaffolds)).mean()) if len(test_scaffolds) else np.nan
    else:
        unseen_scaffold_fraction = np.nan

    mmp_pairs = annotated_pairs_df[annotated_pairs_df.get("is_mmp", False).astype(bool)] if "is_mmp" in annotated_pairs_df else annotated_pairs_df.iloc[0:0]
    train_cores = set(mmp_pairs.loc[mmp_pairs["pair_split"].isin(["Mtrain", "Minter"]), "mmp_core"].dropna()) if "mmp_core" in mmp_pairs else set()
    test_cores = mmp_pairs.loc[mmp_pairs["pair_split"] == "Mtest", "mmp_core"].dropna() if "mmp_core" in mmp_pairs else pd.Series(dtype=object)
    unseen_core_fraction = float((~test_cores.isin(train_cores)).mean()) if len(test_cores) else np.nan
    return {
        "train_eSIM": np.nan,
        "test_eSIM": np.nan,
        "delta_eSIM": np.nan,
        "train_eSALI": np.nan,
        "test_eSALI": np.nan,
        "delta_eSALI": np.nan,
        "train_cliff_prevalence": train_prevalence,
        "test_cliff_prevalence": test_prevalence,
        "delta_cliff_prevalence": test_prevalence - train_prevalence if np.isfinite(train_prevalence) and np.isfinite(test_prevalence) else np.nan,
        "test_to_train_nearest_neighbor_similarity": float(np.mean(1.0 - distances)),
        "unseen_test_scaffold_fraction": unseen_scaffold_fraction,
        "unseen_test_mmp_core_fraction": unseen_core_fraction,
        "n_train_compounds": int(len(train)),
        "n_test_compounds": int(len(test)),
        "label_informed": False,
        "extended_similarity_available": False,
    }
