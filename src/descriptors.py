"""
Descriptor calculation module for QSAR/QSPR framework.

This module provides explicit, deterministic, and auditable descriptor calculation.
All functions are purely functional with no side effects.

Two descriptor sets are provided:
1. Lipinski descriptors - for EDA and inspection (NOT for modeling)
2. Full RDKit 2D descriptors - for modeling
"""

from typing import Dict
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
from rdkit.ML.Descriptors import MoleculeDescriptors


def lipinski_descriptors(mol: Chem.Mol) -> Dict[str, float]:
    """
    Compute standard Lipinski-like descriptors for a molecule.
    
    This function calculates a small set of physicochemical descriptors
    commonly used for drug-likeness assessment and exploratory data analysis.
    These descriptors should NOT be used for model training.
    
    Args:
        mol: RDKit Mol object (assumed to be already curated)
        
    Returns:
        Dictionary with descriptor names and values:
        - MolWt: Molecular weight
        - MolLogP: Crippen logP
        - NumHDonors: Number of hydrogen bond donors
        - NumHAcceptors: Number of hydrogen bond acceptors
        - NumRotatableBonds: Number of rotatable bonds
        - TPSA: Topological polar surface area
        - RingCount: Number of rings
        
    Raises:
        ValueError: If mol is None
    """
    if mol is None:
        raise ValueError("Input molecule is None")
    
    return {
        "MolWt": Descriptors.MolWt(mol),
        "MolLogP": Crippen.MolLogP(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol),
        "TPSA": Descriptors.TPSA(mol),
        "RingCount": Descriptors.RingCount(mol),
    }


def rdkit_2d_descriptors(mol: Chem.Mol) -> Dict[str, float]:
    """
    Compute all RDKit 2D descriptors for a molecule.
    
    This function calculates the complete set of 2D molecular descriptors
    available in RDKit. All descriptors work with 2D molecules and do not
    require 3D coordinates.
    
    Args:
        mol: RDKit Mol object (assumed to be already curated)
        
    Returns:
        Dictionary with all RDKit 2D descriptor names and values.
        Descriptor names match RDKit canonical names.
        
    Raises:
        ValueError: If mol is None
    """
    if mol is None:
        raise ValueError("Input molecule is None")
    
    # Get all descriptor names from RDKit's descriptor list
    descriptor_names = [desc[0] for desc in Descriptors._descList]
    
    # Create calculator
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)
    
    # Calculate descriptors
    values = calc.CalcDescriptors(mol)
    
    # Return as dictionary
    return dict(zip(descriptor_names, values))


def compute_descriptors(
    df: pd.DataFrame,
    mol_col: str = "mol",
    mode: str = "lipinski"
) -> pd.DataFrame:
    """
    Compute descriptors for all molecules in a DataFrame.
    
    Args:
        df: Input DataFrame with molecule column
        mol_col: Column name containing RDKit Mol objects
        mode: "lipinski" or "rdkit"
        
    Returns:
        New DataFrame with original columns plus descriptors (index preserved).
        
    Raises:
        ValueError: If mode is invalid or mol_col is missing
    """
    if mode not in ["lipinski", "rdkit"]:
        raise ValueError(f"Invalid mode '{mode}'. Must be 'lipinski' or 'rdkit'")
    if mol_col not in df.columns:
        raise ValueError(f"Column '{mol_col}' not found in DataFrame")
    
    desc_func = lipinski_descriptors if mode == "lipinski" else rdkit_2d_descriptors
    
    # Get descriptor keys from first valid molecule
    descriptor_keys = []
    for mol in df[mol_col]:
        if mol is not None:
            try:
                descriptor_keys = list(desc_func(mol).keys())
                break
            except:
                pass
    
    # Apply descriptor function to each row
    descriptors_list = []
    for mol in df[mol_col]:
        try:
            descriptors_list.append(desc_func(mol))
        except (ValueError, Exception):
            descriptors_list.append({key: float('nan') for key in descriptor_keys})
    
    desc_df = pd.DataFrame(descriptors_list, index=df.index)
    return pd.concat([df, desc_df], axis=1)
