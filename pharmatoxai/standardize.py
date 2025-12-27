from typing import Optional
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


class PharmaToxCurator:
    def __init__(self):
        # Herramientas de estandarización
        self.disconnector = rdMolStandardize.MetalDisconnector()
        self.remover = rdMolStandardize.SaltRemover()
        self.uncharger = rdMolStandardize.Uncharger()
        self.te = rdMolStandardize.TautomerEnumerator()
        self.normalizer = rdMolStandardize.Normalizer()

    def curate(self, smiles: str) -> Optional[str]:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                return None

            # 1. Desconectar metales (sales orgánicas complejas)
            mol = self.disconnector.disconnect(mol)

            # 2. Normalización de grupos funcionales (nitro, sulfóxidos, etc.)
            mol = self.normalizer.normalize(mol)

            # 3. Remover sales y solventes (deja el fragmento más grande)
            mol = self.remover.StripMol(mol, dontRemoveEverything=True)

            # 4. Neutralización (Uncharge)
            # Nota: Amonios cuaternarios mantienen su [N+]
            mol = self.uncharger.uncharge(mol)

            # 5. Tautómero Canónico (Crucial para eliminar duplicados)
            mol = self.te.Canonicalize(mol)

            # 6. Estereoquímica: Percibir centros quirales y dobles enlaces
            # Esto asegura que la configuración absoluta sea explícita
            Chem.AssignStereochemistry(
                mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
            )

            # 7. SMILES Canónico con Isomería
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        except Exception:
            return None


def curator(df: pd.DataFrame, smiles_col: str = "SMILES") -> pd.DataFrame:
    curator = PharmaToxCurator()
    df = df.copy()
    # Aplicamos la curación
    df["SMILES_clean"] = df[smiles_col].map(curator.curate)

    # Reporte de limpieza
    invalidos = df["SMILES_clean"].isna().sum()
    print(f"Moléculas procesadas: {len(df)}")
    print(f"Moléculas descartadas (error RDKit): {invalidos}")

    # Eliminar duplicados estructurales después de la curación
    # Esto es el "Golden Standard" en QSAR
    antes_dup = len(df)
    df = df.dropna(subset=["SMILES_clean"]).drop_duplicates(subset=["SMILES_clean"])
    print(f"Duplicados eliminados: {antes_dup - invalidos - len(df)}")

    return df
