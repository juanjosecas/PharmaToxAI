"""
2D molecular descriptor calculation using RDKit.
"""

from typing import Optional
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import (
    Descriptors,
    Lipinski,
    Crippen,
    MolSurf,
    rdMolDescriptors
)


# cachear lista una sola vez
_RDKit_DESC_LIST = Descriptors.descList  # list of (name, func)


def calculate_custom_descriptors(mol: Chem.Mol) -> dict:
    """
    Custom 2D descriptors NOT provided directly by RDKit.
    Assumes sanitized 2D molecule.
    """
    if mol is None:
        raise ValueError("mol is None")

    # conteos básicos
    n_atoms = mol.GetNumAtoms()
    n_aromatic = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())

    # carga formal total
    total_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())

    # quaternary ammonium
    has_nr4 = any(
        a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1 and a.GetDegree() == 4
        for a in mol.GetAtoms()
    )

    # Lipinski / Veber derivados
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    rot = Lipinski.NumRotatableBonds(mol)

    return {
        "AromaticAtomFraction": n_aromatic / n_atoms if n_atoms > 0 else np.nan,
        "FormalChargeTotal": total_charge,
        "HasQuaternaryAmmonium": int(has_nr4),
        "HBA_HBD_Ratio": hba / hbd if hbd > 0 else np.nan,
        "VeberViolation": int(rot > 10 or tpsa > 140),
    }


def calculate_2d_descriptors(smiles: str) -> Optional[dict]:
    """
    Calculate a set of 2D molecular descriptors for a SMILES string.

    Args:
        smiles: Input SMILES string

    Returns:
        Dictionary of descriptor names and values or None if invalid

    Example:

        desc = calculate_2d_descriptors("CCO")
        print(desc)

    For an list of SMILES:
        smiles_list = ["CCO", "c1ccccc1", "CC(=O)O"]
        descriptors_list = [calculate_2d_descriptors(smi) for smi in smiles_list]
        for smi, desc in zip(smiles_list, descriptors_list):
            print(f"SMILES: {smi}, Descriptors: {desc}")
    
    To create a DataFrame of descriptors:
        import pandas as pd
        smiles_list = ["CCO", "c1ccccc1", "CC(=O)O"]
        descriptors_list = [calculate_2d_descriptors(smi) for smi in smiles_list]
        df = pd.DataFrame(descriptors_list, index=smiles_list)
        print(df)
    
    To apply to a DataFrame column:
        import pandas as pd
        df = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O"]})
        df_with_desc = calculate_descriptors_dataframe(df, smiles_column="SMILES")
        print(df_with_desc)

    Or, using the calculate_descriptors_dataframe() function for bulk processing, example:
        import pandas as pd
        df = pd.DataFrame({"SMILES": ["CCO", "c1ccccc1", "CC(=O)O"]})
        df_with_desc = calculate_descriptors_dataframe(df, smiles_column="SMILES")
        print(df_with_desc)
    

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

        # =========================
        # Custom descriptors (NOT in RDKit by default)
        # =========================
        custom_desc = calculate_custom_descriptors(mol)
        descriptors.update(custom_desc)

        return descriptors

    except Exception as e:
        print(f"Error calculating descriptors for SMILES {smiles}: {e}")
        return None


def calculate_all_rdkit_2d_descriptors(smiles: str) -> Optional[dict]:
    """
    Calculate ALL RDKit 2D descriptors for a SMILES string.

    Args:
        smiles: Input SMILES string

    Returns:
        dict {descriptor_name: value} or None if SMILES is invalid
    """
    import numpy as np
    import pandas as pd
    from rdkit import Chem


    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    values = {}
    for name, func in _RDKit_DESC_LIST:
        try:
            values[name] = func(mol)
        except Exception:
            # descriptor falla -> NaN, no rompemos el pipeline
            values[name] = np.nan

    return values


def calculate_descriptors_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    use_all_rdkit_descriptors: bool = False,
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

    if use_all_rdkit_descriptors:
        for idx, smiles in enumerate(df[smiles_col]):
            desc = calculate_all_rdkit_2d_descriptors(smiles)
            if desc is not None:
                descriptors_list.append(desc)
                valid_indices.append(idx)
    else:
        for idx, smiles in enumerate(df[smiles_col]):
            desc = calculate_2d_descriptors(smiles)
            if desc is not None:
                descriptors_list.append(desc)
                valid_indices.append(idx)

    # Create dataframe with descriptor columns
    desc_df = pd.DataFrame(descriptors_list, index=valid_indices)

    # Merge with original dataframe
    result_df = df.iloc[valid_indices].copy()
    result_df = pd.concat(
        [result_df.reset_index(drop=True), desc_df.reset_index(drop=True)], axis=1
    )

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
