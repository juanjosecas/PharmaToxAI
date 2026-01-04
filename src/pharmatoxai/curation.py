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

    # Reporte y limpieza
    initial_count = len(df)
    df = df.dropna(subset=["SMILES_clean"]).drop_duplicates(subset=["SMILES_clean"])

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
