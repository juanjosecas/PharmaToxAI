from typing import Optional
import pandas as pd
from rdkit import Chem
from rdkit.Chem import SaltRemover  # <--- IMPORTACIÓN CORREGIDA
from rdkit.Chem.MolStandardize import rdMolStandardize

class PharmaToxCurator:
    def __init__(self):
        # Herramientas del submódulo rdMolStandardize
        self.disconnector = rdMolStandardize.MetalDisconnector()
        self.uncharger = rdMolStandardize.Uncharger()
        self.te = rdMolStandardize.TautomerEnumerator()
        self.normalizer = rdMolStandardize.Normalizer()
        
        # SaltRemover vive en rdkit.Chem.SaltRemover
        self.remover = SaltRemover.SaltRemover() 

    def curate(self, smiles: str) -> Optional[str]:
        try:
            if not isinstance(smiles, str) or not smiles:
                return None
            
            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                return None

            # 1. Desconectar metales (esencial para organometálicos en Tox)
            mol = self.disconnector.disconnect(mol)

            # 2. Normalización de grupos funcionales
            mol = self.normalizer.normalize(mol)

            # 3. Remover sales (deja el fragmento orgánico más grande)
            mol = self.remover.StripMol(mol, dontRemoveEverything=True)

            # 4. Neutralización selectiva (Uncharge)
            mol = self.uncharger.uncharge(mol)

            # 5. Tautómero Canónico (Resolución de ambigüedad estructural)
            mol = self.te.Canonicalize(mol)

            # 6. Configuración absoluta y estereoquímica
            Chem.AssignStereochemistry(
                mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
            )

            # 7. SMILES Canónico Isomérico (Garantiza quiralidad en el string)
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        except Exception:
            return None

def curator(df: pd.DataFrame, smiles_col: str = "SMILES") -> pd.DataFrame:
    worker = PharmaToxCurator()
    df = df.copy()
    
    # Curación con reporte de performance
    df["SMILES_clean"] = df[smiles_col].map(worker.curate)
    
    resumen = {
        "Iniciales": len(df),
        "Inválidos": df["SMILES_clean"].isna().sum(),
        "Duplicados": df.duplicated(subset=["SMILES_clean"]).sum()
    }
    
    df = df.dropna(subset=["SMILES_clean"]).drop_duplicates(subset=["SMILES_clean"])
    
    print(f"Procesadas: {resumen['Iniciales']} | Fallidas: {resumen['Inválidos']} | Duplicados: {resumen['Duplicados']}")
    return df