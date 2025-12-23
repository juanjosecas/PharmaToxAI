"""
2D molecular descriptor calculation using RDKit.
"""

from typing import Optional, List
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen, MolSurf


def calculate_2d_descriptors(smiles: str) -> Optional[dict]:
    """
    Calculate a set of 2D molecular descriptors for a SMILES string.
    
    Args:
        smiles: Input SMILES string
        
    Returns:
        Dictionary of descriptor names and values or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        descriptors = {
            # Basic molecular properties
            "MolWt": Descriptors.MolWt(mol),
            "HeavyAtomMolWt": Descriptors.HeavyAtomMolWt(mol),
            "NumHeavyAtoms": Lipinski.HeavyAtomCount(mol),
            "NumAtoms": mol.GetNumAtoms(),
            
            # Lipinski's Rule of Five descriptors
            "MolLogP": Crippen.MolLogP(mol),
            "NumHDonors": Lipinski.NumHDonors(mol),
            "NumHAcceptors": Lipinski.NumHAcceptors(mol),
            "NumRotatableBonds": Lipinski.NumRotatableBonds(mol),
            
            # Ring information
            "NumAromaticRings": Lipinski.NumAromaticRings(mol),
            "NumAliphaticRings": Lipinski.NumAliphaticRings(mol),
            "NumSaturatedRings": Lipinski.NumSaturatedRings(mol),
            "RingCount": Lipinski.RingCount(mol),
            
            # Surface area descriptors
            "TPSA": MolSurf.TPSA(mol),
            "LabuteASA": MolSurf.LabuteASA(mol),
            
            # Charge and polarity
            "NumHeteroatoms": Lipinski.NumHeteroatoms(mol),
            "FractionCsp3": Lipinski.FractionCSP3(mol),
            
            # Complexity measures
            "BertzCT": Descriptors.BertzCT(mol),
            "NumValenceElectrons": Descriptors.NumValenceElectrons(mol),
            
            # Additional descriptors
            "MolMR": Crippen.MolMR(mol),  # Molar refractivity
            "ExactMolWt": Descriptors.ExactMolWt(mol),
        }
        
        return descriptors
    except Exception as e:
        print(f"Error calculating descriptors for SMILES {smiles}: {e}")
        return None


def calculate_descriptors_dataframe(
    df: pd.DataFrame, smiles_column: str = "SMILES"
) -> pd.DataFrame:
    """
    Calculate 2D molecular descriptors for all SMILES in a dataframe.
    
    Args:
        df: Input dataframe with SMILES column
        smiles_column: Name of the column containing SMILES strings
        
    Returns:
        Dataframe with descriptor features as columns
    """
    descriptors_list = []
    valid_indices = []
    
    for idx, smiles in enumerate(df[smiles_column]):
        desc = calculate_2d_descriptors(smiles)
        if desc is not None:
            descriptors_list.append(desc)
            valid_indices.append(idx)
    
    # Create dataframe with descriptor columns
    desc_df = pd.DataFrame(descriptors_list, index=valid_indices)
    
    # Merge with original dataframe
    result_df = df.iloc[valid_indices].copy()
    result_df = pd.concat([result_df.reset_index(drop=True), desc_df.reset_index(drop=True)], axis=1)
    
    print(f"Calculated descriptors for {len(result_df)} molecules")
    
    return result_df


def get_lipinski_violations(smiles: str) -> int:
    """
    Calculate the number of Lipinski Rule of Five violations.
    
    Args:
        smiles: Input SMILES string
        
    Returns:
        Number of violations (0-4)
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return -1
        
        violations = 0
        
        # MW <= 500
        if Descriptors.MolWt(mol) > 500:
            violations += 1
        
        # LogP <= 5
        if Crippen.MolLogP(mol) > 5:
            violations += 1
        
        # HBD <= 5
        if Lipinski.NumHDonors(mol) > 5:
            violations += 1
        
        # HBA <= 10
        if Lipinski.NumHAcceptors(mol) > 10:
            violations += 1
        
        return violations
    except Exception:
        return -1
