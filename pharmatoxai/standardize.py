"""
SMILES standardization and salt removal using RDKit.
"""

from typing import Optional, List
import pandas as pd
from rdkit import Chem
from rdkit.Chem import SaltRemover


def standardize_smiles(smiles: str) -> Optional[str]:
    """
    Standardize a SMILES string using RDKit.
    
    Args:
        smiles: Input SMILES string
        
    Returns:
        Standardized canonical SMILES string or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Standardize the molecule
        mol = Chem.RemoveHs(mol)
        
        # Generate canonical SMILES
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        
        return canonical_smiles
    except Exception as e:
        print(f"Error standardizing SMILES {smiles}: {e}")
        return None

def tautomer_standardize_smiles(smiles: str) -> Optional[str]:
    """
    Standardize tautomers in a SMILES string using RDKit.
    
    Args:
        smiles: Input SMILES string
    Returns:
        Tautomer-standardized SMILES string or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Use RDKit's tautomer enumeration and select the canonical form
        from rdkit.Chem import rdMolStandardize
        enumerator = rdMolStandardize.TautomerEnumerator()
        tautomer = enumerator.Canonicalize(mol)
        
        # Generate SMILES
        tautomer_smiles = Chem.MolToSmiles(tautomer, canonical=True)
        
        return tautomer_smiles
    except Exception as e:
        print(f"Error standardizing tautomers for SMILES {smiles}: {e}")
        return None

def remove_salts(smiles: str) -> Optional[str]:
    """
    Remove salts from a SMILES string using RDKit.
    
    Args:
        smiles: Input SMILES string
        
    Returns:
        SMILES string with salts removed or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Initialize salt remover
        remover = SaltRemover.SaltRemover()
        
        # Remove salts
        mol_no_salt = remover.StripMol(mol)
        
        # Generate SMILES
        clean_smiles = Chem.MolToSmiles(mol_no_salt, canonical=True)
        
        return clean_smiles
    except Exception as e:
        print(f"Error removing salts from SMILES {smiles}: {e}")
        return None


def curate_smiles_dataframe(df: pd.DataFrame, smiles_column: str = "SMILES", tautomer_standardize=True) -> pd.DataFrame:
    """
    Curate a dataframe containing SMILES strings.
    
    Applies standardization and salt removal to all SMILES in the dataframe.
    
    Args:
        df: Input dataframe with SMILES column
        smiles_column: Name of the column containing SMILES strings
        
    Returns:
        Dataframe with curated SMILES and invalid entries removed
    """
    df_copy = df.copy()
    
    # Apply salt removal
    df_copy[f"{smiles_column}_no_salt"] = df_copy[smiles_column].apply(remove_salts)
    
    # Apply standardization
    df_copy[f"{smiles_column}_standardized"] = df_copy[f"{smiles_column}_no_salt"].apply(
        standardize_smiles
    )
    
    # Remove invalid entries
    df_curated = df_copy[df_copy[f"{smiles_column}_standardized"].notna()].copy()
    
    # Replace original SMILES with curated version
    df_curated[smiles_column] = df_curated[f"{smiles_column}_standardized"]

    if tautomer_standardize:
        # Apply tautomer standardization
        df_curated[smiles_column] = df_curated[smiles_column].apply(tautomer_standardize_smiles)
        # Remove any entries that became invalid after tautomer standardization
        df_curated = df_curated[df_curated[smiles_column].notna()].copy()
    
    # Drop intermediate columns
    df_curated = df_curated.drop(
        columns=[f"{smiles_column}_no_salt", f"{smiles_column}_standardized"]
    )
    
    print(f"Original entries: {len(df)}")
    print(f"Valid entries after curation: {len(df_curated)}")
    print(f"Removed {len(df) - len(df_curated)} invalid entries")
    
    return df_curated
