"""
Shared utility functions for first_code_idea notebooks.

This module consolidates common functions that were duplicated across multiple
notebooks to reduce redundancy and improve maintainability.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional


# ==============================================================================
# Data I/O Functions
# ==============================================================================

def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load a dataset from various file formats.
    
    Parameters:
        file_path: Path to the data file
        
    Returns:
        DataFrame with loaded data
        
    Supported formats: CSV, Excel (.xls/.xlsx), JSON, Parquet, Feather, Pickle, TSV/Tab
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(file_path)
    elif ext in [".xls", ".xlsx"]:
        return pd.read_excel(file_path)
    elif ext == ".json":
        return pd.read_json(file_path)
    elif ext == ".parquet":
        return pd.read_parquet(file_path)
    elif ext == ".feather":
        return pd.read_feather(file_path)
    elif ext in [".pkl", ".pickle"]:
        return pd.read_pickle(file_path)
    elif ext in [".tsv", ".tab"]:
        return pd.read_csv(file_path, sep="\t")
    else:
        raise ValueError(f"Unsupported file format: {ext}")


# Alias for load_dataset (used in cleaning notebooks)
read_data = load_dataset


def save_dataframe(df: pd.DataFrame, file_path: str) -> None:
    """
    Save a DataFrame to various file formats.
    
    Parameters:
        df: DataFrame to save
        file_path: Output file path
        
    Supported formats: CSV, Excel (.xls/.xlsx), JSON, Parquet, Pickle, TSV/Tab
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        df.to_csv(file_path, index=False)
    elif ext in [".xls", ".xlsx"]:
        df.to_excel(file_path, index=False)
    elif ext == ".json":
        df.to_json(file_path, orient="records", lines=True)
    elif ext == ".parquet":
        df.to_parquet(file_path, index=False)
    elif ext == ".pkl":
        df.to_pickle(file_path)
    elif ext in [".tsv", ".tab"]:
        df.to_csv(file_path, sep="\t", index=False)
    else:
        raise ValueError(f"Unsupported file format: {ext}")


# ==============================================================================
# CAS to SMILES Conversion
# ==============================================================================

def cas_to_smiles(cas: str) -> Optional[str]:
    """
    Convert CAS number to SMILES using cirpy service.
    
    Parameters:
        cas: CAS registry number
        
    Returns:
        SMILES string or None if conversion fails
    """
    try:
        import cirpy
        smiles = cirpy.resolve(cas, 'smiles')
        return smiles
    except Exception:
        return None


# ==============================================================================
# RDKit Molecular Descriptor Functions
# ==============================================================================

# Descriptor names (fixed order for consistency)
DESCRIPTOR_NAMES = [
    "MolWt", "LogP", "TPSA", "HBD", "HBA",
    "NumRings", "NumRotBonds", "FracCSP3",
    "NumHeavyAtoms", "FormalCharge", "AromaticProportion"
]


def _is_mol(x):
    """Check if object is an RDKit Mol object."""
    from rdkit.Chem.rdchem import Mol
    return isinstance(x, Mol)


def _safe_mol_from_smiles(s):
    """Convert SMILES to RDKit Mol object safely."""
    from rdkit import Chem
    if pd.isna(s):
        return None
    try:
        return Chem.MolFromSmiles(str(s))
    except Exception:
        return None


def _formal_charge(m):
    """Calculate total formal charge of a molecule."""
    return int(sum(a.GetFormalCharge() for a in m.GetAtoms()))


def _aromatic_proportion(m):
    """Calculate proportion of aromatic atoms in a molecule."""
    from rdkit.Chem import rdMolDescriptors
    heavy = rdMolDescriptors.CalcNumHeavyAtoms(m)
    if heavy == 0:
        return 0.0
    arom = sum(int(a.GetIsAromatic()) for a in m.GetAtoms())
    return arom / heavy


def calc_basic_rdkit_descriptors(mol):
    """
    Calculate basic RDKit molecular descriptors.
    
    Parameters:
        mol: RDKit Mol object
        
    Returns:
        Dictionary with descriptor names and values
    """
    from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski
    
    if not _is_mol(mol):
        return {k: np.nan for k in DESCRIPTOR_NAMES}
    
    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Crippen.MolLogP(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "NumRings": rdMolDescriptors.CalcNumRings(mol),
        "NumRotBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "FracCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "NumHeavyAtoms": rdMolDescriptors.CalcNumHeavyAtoms(mol),
        "FormalCharge": _formal_charge(mol),
        "AromaticProportion": _aromatic_proportion(mol),
    }


# ==============================================================================
# SMILES Standardization
# ==============================================================================

def estandarizar_smiles(
    smiles: str,
    keep_stereo: bool = True,
    remove_hs: bool = True,
    tautomers: bool = True,
    neutral: bool = False
) -> Optional[str]:
    """
    Standardize SMILES string using RDKit MolStandardize.
    
    Pipeline: Cleanup → MetalDisconnector → LargestFragment → Normalize → 
              Reionize → Uncharge → RemoveHs → TautomerCanonical → SMILES
    
    Parameters:
        smiles: Input SMILES string
        keep_stereo: Preserve stereochemistry
        remove_hs: Remove explicit hydrogens
        tautomers: Canonicalize tautomers
        neutral: Neutralize charges where applicable
        
    Returns:
        Canonical SMILES string or None if standardization fails
    """
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize as ST
    
    if smiles is None:
        return None
    
    try:
        mol = Chem.MolFromSmiles(str(smiles), sanitize=True)
        if mol is None:
            return None

        # Initialize standardizers
        normalizer = ST.Normalizer()
        reionizer = ST.Reionizer()
        uncharger = ST.Uncharger()
        largest = ST.LargestFragmentChooser()
        metal = ST.MetalDisconnector()
        
        # Standardization pipeline
        mol = ST.Cleanup(mol)
        mol = metal.Disconnect(mol)
        mol = largest.choose(mol)
        mol = normalizer.normalize(mol)
        mol = reionizer.reionize(mol)
        
        if neutral:
            mol = uncharger.uncharge(mol)
        
        if remove_hs:
            mol = Chem.RemoveHs(mol)
        
        if tautomers:
            tauto = ST.TautomerEnumerator()
            mol = tauto.Canonicalize(mol)
        
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=keep_stereo, canonical=True)
    
    except Exception:
        return None


# ==============================================================================
# Helper Functions for Data Analysis
# ==============================================================================

def detectar_categoricas(df: pd.DataFrame, umbral_unico: int = 10) -> list:
    """
    Detect categorical columns in a DataFrame.
    
    Parameters:
        df: Input DataFrame
        umbral_unico: Threshold for unique values to consider column categorical
        
    Returns:
        List of column names detected as categorical
    """
    categoricas = []
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].nunique() <= umbral_unico:
            categoricas.append(col)
    return categoricas


def _is_near_integer_series(s: pd.Series, tol: float = 1e-6) -> bool:
    """
    Check if a numeric series contains values very close to integers.
    
    Parameters:
        s: Pandas Series
        tol: Tolerance for considering a value as integer
        
    Returns:
        True if most non-null values are near integers
    """
    if not pd.api.types.is_numeric_dtype(s):
        return False
    valid = s.dropna()
    if len(valid) == 0:
        return False
    diff = np.abs(valid - np.round(valid))
    return (diff < tol).mean() > 0.95
