"""
Molecular curation module.

This module provides RDKit-based SMILES standardization with chemically-aware
charge handling and stereochemistry preservation.
"""

import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

# Initialize RDKit standardization objects globally
_metal_disconnector = rdMolStandardize.MetalDisconnector()
_largest_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
_normalizer = rdMolStandardize.Normalizer()
_reionizer = rdMolStandardize.Reionizer()
_uncharger = rdMolStandardize.Uncharger()

# Try to import TautomerEnumerator if available in current RDKit version
try:
    _tautomer_enumerator = rdMolStandardize.TautomerEnumerator()
    _tautomer_available = True
except (AttributeError, ImportError):
    _tautomer_available = False


def has_quaternary_ammonium(mol: Chem.Mol) -> bool:
    """
    Check if molecule contains quaternary ammonium (NR4+).
    
    Args:
        mol: RDKit molecule object
        
    Returns:
        True if molecule contains N with atomic number 7, formal charge +1, degree 4
    """
    if mol is None:
        return False
    for atom in mol.GetAtoms():
        if (atom.GetAtomicNum() == 7 and 
            atom.GetFormalCharge() == 1 and 
            atom.GetDegree() == 4):
            return True
    return False


def standardize_smiles(
    smiles: str,
    keep_stereo: bool = True,
    remove_hs: bool = True,
    canonical_tautomers: bool = True,
    neutralize: bool = False
) -> str | None:
    """
    Standardize SMILES using RDKit pipeline with quaternary ammonium protection.
    
    Args:
        smiles: Input SMILES string
        keep_stereo: Preserve stereochemistry (default: True)
        remove_hs: Remove explicit hydrogens (default: True)
        canonical_tautomers: Apply tautomer canonicalization (default: True)
        neutralize: Neutralize charges except quaternary ammonium (default: False)
        
    Returns:
        Canonical SMILES string or None if standardization fails
    """
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
        if mol is None:
            return None
        
        mol = rdMolStandardize.Cleanup(mol)
        mol = _metal_disconnector.Disconnect(mol)
        mol = _largest_fragment_chooser.choose(mol)
        mol = _normalizer.normalize(mol)
        mol = _reionizer.reionize(mol)
        
        if neutralize and not has_quaternary_ammonium(mol):
            mol = _uncharger.uncharge(mol)
        
        if remove_hs:
            mol = Chem.RemoveHs(mol)
        
        if canonical_tautomers and _tautomer_available:
            mol = _tautomer_enumerator.Canonicalize(mol)
        
        Chem.SanitizeMol(mol)
        
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=keep_stereo)
    except Exception:
        return None


def curate_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    keep_stereo: bool = True,
    neutralize: bool = False
) -> pd.DataFrame:
    """
    Curate DataFrame by standardizing SMILES and removing duplicates.
    
    Args:
        df: Input DataFrame
        smiles_col: Column name containing SMILES strings
        keep_stereo: Preserve stereochemistry (default: True)
        neutralize: Neutralize charges except quaternary ammonium (default: False)
        
    Returns:
        New DataFrame with standardized SMILES column and duplicates removed
    """
    df_result = df.copy()
    
    df_result["smiles_std"] = df_result[smiles_col].apply(
        lambda s: standardize_smiles(
            s, 
            keep_stereo=keep_stereo, 
            neutralize=neutralize
        )
    )
    
    df_result = df_result[df_result["smiles_std"].notna()].copy()
    df_result = df_result.drop_duplicates(subset=["smiles_std"]).copy()
    
    return df_result
