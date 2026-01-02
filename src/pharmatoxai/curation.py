from typing import Optional
import pandas as pd


class PharmaToxCurator:
    """
    Curador químico para QSAR / Toxicología.

    Pipeline:
      Cleanup
      → MetalDisconnector
      → LargestFragmentChooser
      → Normalizer
      → Reionizer
      → (Uncharger opcional)
      → (RemoveHs opcional)
      → Tautomer Canonicalization
      → SMILES canónico isomérico

    Example:
        curator = PharmaToxCurator(keep_stereo=True, neutral=True)
        clean = curator.curate("C[N+](C)(C)C.Cl")
    """

    def __init__(
        self,
        keep_stereo: bool = True,
        remove_hs: bool = True,
        tautomers: bool = True,
        neutral: bool = False,
    ):
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize as ST

        self._Chem = Chem
        self._ST = ST
        # Configuración
        self.keep_stereo = keep_stereo
        self.remove_hs = remove_hs
        self.tautomers = tautomers
        self.neutral = neutral

        # Inicializadores RDKit (crear una sola vez)
        self._normalizer = self._ST.Normalizer()
        self._reionizer = self._ST.Reionizer()
        self._uncharger = self._ST.Uncharger()
        self._largest = self._ST.LargestFragmentChooser()
        self._metal = self._ST.MetalDisconnector()
        self._tauto = (
            self._ST.TautomerEnumerator()
            if hasattr(self._ST, "TautomerEnumerator")
            else None
        )

    def curate(self, smiles: str) -> Optional[str]:
        """
        Curate a SMILES string using RDKit standardization steps.

        Example:
            clean = curator.curate("O=C([O-])C.[Na+]")
        """
        if not isinstance(smiles, str) or not smiles:
            return None

        try:
            mol = self._Chem.MolFromSmiles(smiles, sanitize=True)
            if mol is None:
                return None

            # 1) Cleanup general (PASO CRÍTICO)
            mol = self._ST.Cleanup(mol)

            # 2) Desconectar metal–ligando
            mol = self._metal.Disconnect(mol)

            # 3) Quedarse con el fragmento mayor (quita sales/solventes)
            mol = self._largest.choose(mol)

            # 4) Normalización química
            mol = self._normalizer.normalize(mol)
            mol = self._reionizer.reionize(mol)

            # 5) Neutralización (opcional)
            if self.neutral:
                mol = self._uncharger.uncharge(mol)

            # 6) Quitar Hs explícitos (opcional, recomendado para ML)
            if self.remove_hs:
                mol = self._Chem.RemoveHs(mol)

            # 7) Canonizar tautómeros (opcional)
            if self.tautomers and self._tauto is not None:
                mol = self._tauto.Canonicalize(mol)

            # 8) Asegurar estereoquímica
            self._Chem.AssignStereochemistry(
                mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
            )

            # 9) Exportar SMILES canónico
            return self._Chem.MolToSmiles(
                mol,
                canonical=True,
                isomericSmiles=self.keep_stereo,
            )

        except Exception:
            return None


def stdsmi(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    verbose: bool = True,
    **curator_kwargs,
) -> pd.DataFrame:
    """
    Aplica curación química a un DataFrame y elimina inválidos/duplicados.

    Parameters adicionales se pasan a PharmaToxCurator:
      keep_stereo, remove_hs, tautomers, neutral

    Example:
        df_clean = stdsmi(df, smiles_col="SMILES", neutral=True)
    """
    worker = PharmaToxCurator(**curator_kwargs)
    df = df.copy()

    df["SMILES_clean"] = df[smiles_col].map(worker.curate)

    n_initial = len(df)
    n_invalid = df["SMILES_clean"].isna().sum()

    df = df.dropna(subset=["SMILES_clean"])
    n_duplicates = df.duplicated(subset=["SMILES_clean"]).sum()

    df = df.drop_duplicates(subset=["SMILES_clean"])

    if verbose:
        print(
            f"Procesadas: {n_initial} | "
            f"Fallidas: {n_invalid} | "
            f"Duplicados: {n_duplicates}"
        )

    return df


def deduplicate_smiles(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: Optional[str] = None,
    method: str = "median",
) -> pd.DataFrame:
    """
    Elimina filas duplicadas basándose en una columna de SMILES.

    Args:
        df: DataFrame de entrada
        smiles_col: Nombre de la columna que contiene SMILES
        target_col: Nombre de la columna objetivo
        method: Método para agregar valores objetivo ('mean', 'median', 'first', 'last', 'min', 'max', 'random')

    Returns:
        DataFrame sin filas duplicadas basadas en SMILES

    Example:
        df_unique = deduplicate_smiles(df, smiles_col="SMILES", target_col="Activity")
    """
    df_clean = df.copy()
    if target_col and target_col in df_clean.columns:
        aggregation_methods = {
            "mean": "mean",
            "median": "median",
            "first": "first",
            "last": "last",
            "min": "min",
            "max": "max",
            "random": lambda x: x.sample(n=1).iloc[0],
        }
        if method not in aggregation_methods:
            raise ValueError(f"Método desconocido: {method}")

        agg_func = aggregation_methods[method]
        df_clean = df_clean.groupby(smiles_col, as_index=False).agg({target_col: agg_func})
    else:
        df_clean = df_clean.drop_duplicates(subset=[smiles_col])

    print(f"Duplicados eliminados con {method}: {len(df) - len(df_clean)}")

    return df_clean
