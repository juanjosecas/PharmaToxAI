import pandas as pd
import numpy as np
from typing import Optional, List
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as ST
from rdkit import RDLogger

# Silenciar warnings innecesarios de RDKit
RDLogger.DisableLog("rdApp.*")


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

        # Inicialización de herramientas de estandarización
        self._normalizer = ST.Normalizer()
        self._reionizer = ST.Reionizer()
        self._uncharger = ST.Uncharger()
        self._largest = ST.LargestFragmentChooser()
        self._metal = ST.MetalDisconnector()

        if self.tautomers:
            self._tauto = ST.TautomerEnumerator()
            # Intento de configurar parámetros según versión de RDKit
            try:
                # Versión moderna
                params = self._tauto.GetParameters()
                params.preserveStereo = self.keep_stereo
                self._tauto.SetParameters(params)
            except AttributeError:
                # Versión antigua: RDKit antes de 2021.09
                # En versiones viejas, preserveStereo no siempre es configurable
                # o se accede de forma distinta.
                if hasattr(self._tauto, "SetPreserveStereo"):
                    self._tauto.SetPreserveStereo(self.keep_stereo)

    def curate(self, smiles: str) -> Optional[str]:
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
                mol = self._tauto.Canonicalize(mol)

            # 4. Post-procesado final
            if self.remove_hs:
                mol = Chem.RemoveHs(mol)

            if self.keep_stereo:
                Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
            else:
                Chem.RemoveStereochemistry(mol)

            # Validar valencia final antes de exportar
            mol.UpdatePropertyCache(strict=False)

            return Chem.MolToSmiles(
                mol, canonical=True, isomericSmiles=self.keep_stereo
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

        Chem.SanitizeMol(mol)

        return Chem.MolToSmiles(mol, canonical=True)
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


def cas_to_smiles(cas: str) -> Optional[str]:
    """
    Convert CAS registry number to SMILES string using the NIH CACTUS service.
    
    This function queries the Chemical Identifier Resolver service (cirpy)
    to convert CAS numbers to SMILES representations. Useful for datasets
    that only provide CAS identifiers.
    
    Args:
        cas: CAS registry number (e.g., '50-00-0' for formaldehyde)
    
    Returns:
        SMILES string if conversion succeeds, None otherwise
    
    Requires:
        cirpy package (install with: pip install cirpy)
    
    Example:
        >>> smiles = cas_to_smiles('50-00-0')
        >>> print(smiles)
        'C=O'
        
        >>> df['SMILES'] = df['CAS'].apply(cas_to_smiles)
        >>> df = df.dropna(subset=['SMILES'])
    
    Note:
        This function requires an internet connection to query the NIH CACTUS
        Chemical Identifier Resolver service. Failures may occur due to:
        - Invalid CAS numbers
        - Network connectivity issues
        - Service unavailability
    """
    try:
        import cirpy
        smiles = cirpy.resolve(cas, 'smiles')
        return smiles
    except ImportError:
        raise ImportError(
            "cirpy is required for CAS to SMILES conversion. "
            "Install it with: pip install cirpy"
        )
    except Exception:
        # Return None for any conversion failure (invalid CAS, network error, etc.)
        return None


# Alias for backward compatibility
stdsmi = standard_smiles
