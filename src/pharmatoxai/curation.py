"""Chemical curation utilities.

Recommended public entry points:

- DataFrames or batches: use standard_smiles().
- Single molecules: instantiate PharmaToxCurator and call curate().
- Lightweight identity helpers are internal implementation details.
"""

import numpy as np
import pandas as pd
import warnings

from rdkit import Chem
from rdkit import RDLogger
from functools import partial
from typing import Optional, List
from concurrent.futures import ProcessPoolExecutor
from rdkit.Chem.MolStandardize import rdMolStandardize as ST

# Silenciar warnings innecesarios de RDKit
RDLogger.DisableLog("rdApp.*")


def remove_tetrahedral_stereochemistry_keep_ez(mol):
    """
    Remove only tetrahedral chirality (R/S) while preserving
    double-bond stereochemistry (E/Z).
    """
    mol = Chem.Mol(mol)

    for atom in mol.GetAtoms():
        atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


class PharmaToxCurator:
    def __init__(
        self,
        keep_stereo: bool = True,
        remove_hs: bool = True,
        tautomers: bool = True,
        neutral: bool = False,
    ):
        self.keep_stereo = keep_stereo
        self.remove_hs = remove_hs
        self.tautomers = tautomers
        self.neutral = neutral

        # Herramientas de estandarización
        self._normalizer = ST.Normalizer()
        self._reionizer = ST.Reionizer()
        self._uncharger = ST.Uncharger()
        self._largest = ST.LargestFragmentChooser()
        self._metal = ST.MetalDisconnector()

        if self.tautomers:
            self._tauto = ST.TautomerEnumerator()
            # Configuración robusta de parámetros
            try:
                params = self._tauto.GetParameters()
                # Evita que el proceso borre centros quirales
                params.preserveStereo = self.keep_stereo
                # Evita que la tautomerización invierta la quiralidad si se mantiene
                params.reassignStereo = self.keep_stereo
                # Límite para evitar cuelgues en moléculas complejas
                params.maxTautomers = 100
                self._tauto.SetParameters(params)
            except Exception:
                # Fallback para versiones de RDKit donde GetParameters no existe
                if hasattr(self._tauto, "SetMaxTautomers"):
                    self._tauto.SetMaxTautomers(100)

    def curate(self, smiles: str) -> Optional[str]:
        """
        Standardize a single SMILES string using the configured curation pipeline.

        Applies metal disconnection, fragment selection, bond normalization,
        optional neutralization, optional tautomer canonicalization, hydrogen
        removal, and stereo assignment in sequence. If keep_stereo=False,
        only tetrahedral chirality (R/S) is removed; double-bond E/Z
        stereochemistry is preserved.

        Args:
            smiles: Input SMILES string to curate.

        Returns:
            Canonical SMILES string after curation, or None if the input is
            invalid or curation fails at any step.
        """
        if not isinstance(smiles, str) or not smiles:
            return None
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            # 1. Fragmentos y Metales (Limpieza grosera)
            mol = self._metal.Disconnect(mol)
            mol = self._largest.choose(mol)

            # 2. Estandarización de enlaces y cargas
            mol = ST.Cleanup(mol)
            mol = self._normalizer.normalize(mol)

            if self.neutral:
                mol = self._uncharger.uncharge(mol)
            mol = self._reionizer.reionize(mol)

            # 3. Tautómeros (Paso más costoso computacionalmente)
            if self.tautomers:
                # Intentar canonicalizar preservando información
                try:
                    mol = self._tauto.Canonicalize(mol)
                except Exception:
                    # Si falla la tautomerización, seguimos con el mol previo
                    pass

            # 4. Post-procesado final
            if self.remove_hs:
                mol = Chem.RemoveHs(mol)

            if self.keep_stereo:
                Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
            else:
                mol = remove_tetrahedral_stereochemistry_keep_ez(mol)

            # Validar valencia final antes de exportar
            mol.UpdatePropertyCache(strict=False)

            return Chem.MolToSmiles(
                mol, canonical=True, isomericSmiles=True
            )
        except Exception:
            return None


def _parallel_worker(smiles_list: List[str], **kwargs):
    """Función auxiliar para el pool de procesos."""
    worker = PharmaToxCurator(**kwargs)
    return [worker.curate(s) for s in smiles_list]


def standard_smiles(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    n_jobs: int = -1,
    chunksize: int = 1000,
    deduplicate: bool = True,
    deduplicate_method: str = "median",
    target_col: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Versión paralelizada de la curación química.
    n_jobs: -1 usa todos los cores.
    """
    import multiprocessing

    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    smiles_series = df[smiles_col].astype(str).tolist()

    # Dividir la lista en trozos para los workers
    chunks = [
        smiles_series[i : i + chunksize]
        for i in range(0, len(smiles_series), chunksize)
    ]

    print(f"Curando {len(df)} moléculas usando {n_jobs} cores...")

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        func = partial(_parallel_worker, **kwargs)
        results = list(executor.map(func, chunks))

    # Aplanar lista de resultados
    df["SMILES_clean"] = [item for sublist in results for item in sublist]

    # Eliminar filas inválidas
    initial_count = len(df)
    df = df.dropna(subset=["SMILES_clean"]).reset_index(drop=True)

    # Deduplicar si es necesario
    if deduplicate:
        df = deduplicate_smiles(
            df,
            smiles_col="SMILES_clean",
            target_col=target_col,
            method=deduplicate_method,
        ).reset_index(drop=True)

    print(f"Finalizado. Válidas y únicas: {len(df)} / {initial_count}")
    return df


def _smiles_to_identity(smiles: str) -> Optional[str]:
    """
    Convert SMILES to a standardized, canonical identity SMILES.
    Tetrahedral chirality (R/S) is removed while double-bond E/Z
    stereochemistry is preserved.
    Returns None if invalid.
    """
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize as ST

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # --- standardization pipeline ---
        mol = ST.LargestFragmentChooser().choose(mol)
        mol = ST.Uncharger().uncharge(mol)
        mol = remove_tetrahedral_stereochemistry_keep_ez(mol)

        Chem.SanitizeMol(mol)

        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def deduplicate_smiles(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: Optional[str] = None,
    method: str = "median",
    random_state: int = 42,
    max_target_std: Optional[float] = None,
) -> pd.DataFrame:
    """
    Deduplicate rows by chemical identity (RDKit standardized canonical SMILES).

    Notes:
    - Identity is defined via RDKit standardization + canonical SMILES.
    - Original SMILES are preserved.
    """

    df = df.copy()

    # -------------------------
    # Compute chemical identity
    # -------------------------
    df["_identity_smiles"] = df[smiles_col].apply(_smiles_to_identity)
    df = df.dropna(subset=["_identity_smiles"])

    # -------------------------
    # With target aggregation
    # -------------------------
    if target_col and target_col in df.columns:
        agg_map = {
            "mean": "mean",
            "median": "median",
            "first": "first",
            "last": "last",
            "min": "min",
            "max": "max",
            "random": lambda x: x.sample(1, random_state=random_state).iloc[0],
        }

        if method not in agg_map:
            raise ValueError(f"Unknown aggregation method: {method}")

        # sanity check on dispersion
        if max_target_std is not None:
            stds = df.groupby("_identity_smiles")[target_col].std()
            bad = stds[stds > max_target_std]
            if not bad.empty:
                raise ValueError(f"High target dispersion for {len(bad)} identities")

        # aggregate target
        target_agg = (
            df.groupby("_identity_smiles")[target_col]
            .agg(agg_map[method])
            .rename(target_col)
        )

        # keep first occurrence of metadata per identity
        meta = df.drop(columns=[target_col]).drop_duplicates(
            subset=["_identity_smiles"]
        )

        df_clean = meta.merge(
            target_agg.reset_index(),
            on="_identity_smiles",
            how="inner",
        )

    else:
        df_clean = df.drop_duplicates(subset=["_identity_smiles"])

    # -------------------------
    # Cleanup
    # -------------------------
    df_clean = df_clean.drop(columns=["_identity_smiles"])

    return df_clean


def remove_outliers(
    df: pd.DataFrame,
    target_col: str,
    method: str = "iqr",
    threshold: Optional[float] = None,
) -> pd.DataFrame:
    """
    Remove outliers from the target variable using multiple detection criteria.

    Removes rows where the target variable is identified as an outlier.
    Does not modify the target values, only filters rows.

    Parameters:
        df: Input DataFrame containing the target variable
        target_col: Name of the target column to check for outliers
        method: Outlier detection method. Options:
            - "iqr": Interquartile Range method (default)
            - "zscore": Standard Z-score method
            - "modified_zscore": Modified Z-score using Median Absolute Deviation
            - "percentile": Percentile-based method
        threshold: Detection threshold (interpretation varies by method).
            If None, uses method-specific defaults:
            - "iqr": 1.5 (standard IQR multiplier)
            - "zscore": 3.0 (typical Z-score cutoff)
            - "modified_zscore": 3.5 (robust cutoff for MAD-based method)
            - "percentile": 1.0 (trim 1% from each tail)
            Method-specific interpretation:
            - "iqr": Values outside [Q1 - threshold*IQR, Q3 + threshold*IQR]
            - "zscore": Absolute Z-scores above threshold
            - "modified_zscore": Modified Z-scores above threshold
            - "percentile": Values below threshold% and above (100-threshold)%

    Returns:
        DataFrame with outlier rows removed

    Raises:
        ValueError: If method is not recognized or target_col not found

    Examples:
        >>> df_clean = remove_outliers(df, "Activity", method="iqr")
        >>> df_clean = remove_outliers(df, "LogP", method="zscore", threshold=2.5)
        >>> df_clean = remove_outliers(df, "IC50", method="percentile", threshold=2.5)
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    df_clean = df.copy()
    target_values = df_clean[target_col].dropna()

    if len(target_values) == 0:
        raise ValueError(f"No valid values in target column '{target_col}'")

    # Set method-specific default thresholds
    method_defaults = {
        "iqr": 1.5,
        "zscore": 3.0,
        "modified_zscore": 3.5,
        "percentile": 1.0,
    }

    if method not in method_defaults:
        valid_methods = "', '".join(method_defaults.keys())
        raise ValueError(
            f"Unknown method '{method}'. Choose from: '{valid_methods}'"
        )

    if threshold is None:
        threshold = method_defaults[method]

    # Compute mask based on method
    if method == "iqr":
        q1 = target_values.quantile(0.25)
        q3 = target_values.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        mask = (df_clean[target_col] >= lower_bound) & (df_clean[target_col] <= upper_bound)

    elif method == "zscore":
        mean = target_values.mean()
        std = target_values.std()
        if std == 0:
            raise ValueError("Standard deviation is zero, cannot compute Z-scores")
        z_scores = np.abs((df_clean[target_col] - mean) / std)
        mask = z_scores <= threshold

    elif method == "modified_zscore":
        median = target_values.median()
        mad = np.median(np.abs(target_values - median))
        if mad == 0:
            raise ValueError("MAD is zero, cannot compute modified Z-scores")
        # 0.6745 is the 0.75 quantile of standard normal distribution
        # Makes MAD consistent with standard deviation for normal distributions
        modified_z_scores = 0.6745 * np.abs((df_clean[target_col] - median) / mad)
        mask = modified_z_scores <= threshold

    elif method == "percentile":
        if threshold <= 0 or threshold >= 50:
            raise ValueError("Percentile threshold must be between 0 and 50")
        lower_bound = target_values.quantile(threshold / 100)
        upper_bound = target_values.quantile(1 - threshold / 100)
        mask = (df_clean[target_col] >= lower_bound) & (df_clean[target_col] <= upper_bound)

    # Preserve NaN values regardless of outlier status
    target_isna = df_clean[target_col].isna()
    df_clean = df_clean[mask | target_isna]

    return df_clean


def stdsmi(*args, **kwargs) -> pd.DataFrame:
    """Deprecated wrapper for standard_smiles()."""
    warnings.warn(
        "stdsmi() is deprecated. Use standard_smiles() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return standard_smiles(*args, **kwargs)


# ============================================================
# Chemical utility helpers
# ============================================================


def is_valid_smiles(smiles: str) -> bool:
    """
    Check whether a SMILES string can be parsed by RDKit.

    Parameters:
        smiles: SMILES string to validate.

    Returns:
        True if RDKit can parse the string into a valid molecule, False otherwise.

    Example:
        is_valid_smiles("CCO")      # True
        is_valid_smiles("invalid")  # False
    """
    if not isinstance(smiles, str) or not smiles:
        return False
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None


def smiles_to_inchikey(smiles: str) -> Optional[str]:
    """
    Convert a SMILES string to its InChIKey.

    Parameters:
        smiles: SMILES string of the molecule.

    Returns:
        InChIKey string, or None if the SMILES is invalid or conversion fails.

    Example:
        key = smiles_to_inchikey("CCO")
    """
    from rdkit.Chem.inchi import MolToInchiKey

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MolToInchiKey(mol)
    except Exception:
        return None


def count_stereocenters(smiles: str) -> Optional[int]:
    """
    Count the number of atom stereocenters in a molecule.

    Parameters:
        smiles: SMILES string of the molecule.

    Returns:
        Integer number of stereocenters, or None if the SMILES is invalid.

    Example:
        n = count_stereocenters("C[C@@H](O)CC")  # 1
    """
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return rdMolDescriptors.CalcNumAtomStereoCenters(mol)
    except Exception:
        return None


def detect_mixture(smiles: str) -> bool:
    """
    Detect whether a SMILES string represents a mixture or salt (multiple components).

    A SMILES with a dot ('.') separator contains more than one disconnected fragment.

    Parameters:
        smiles: SMILES string to inspect.

    Returns:
        True if more than one component is present, False otherwise.
        Returns False for invalid or empty input.

    Example:
        detect_mixture("[Na+].[Cl-]")  # True
        detect_mixture("CCO")          # False
    """
    if not isinstance(smiles, str) or not smiles:
        return False
    return "." in smiles


# help, example usage
# from curation import PharmaToxCurator, standard_smiles, deduplicate_smiles, remove_outliers

# if df has a "SMILES" column and a "Target" column:
# curator = PharmaToxCurator(keep_stereo=True, remove_hs=True, tautomers=True, neutral=False)
# df_curated = standard_smiles(df, smiles_col="SMILES", n_jobs=4, deduplicate=True, target_col="Target", method="median")
# df_clean = remove_outliers(df_curated, target_col="Target", method="iqr", threshold=1.5)
