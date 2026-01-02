"""
Feature generation utilities using RDKit (descriptors + fingerprints).
"""

from typing import Optional, List, TYPE_CHECKING
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from rdkit import Chem


_RDKit_DESC_LIST = None


def calculate_custom_descriptors(mol) -> dict:
    """
    Custom 2D descriptors NOT provided directly by RDKit.
    Assumes sanitized 2D molecule.

    Example:
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CCO")
        desc = calculate_custom_descriptors(mol)
    """
    from rdkit.Chem import Lipinski, rdMolDescriptors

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
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski, Crippen, MolSurf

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

    Example:
        desc = calculate_all_rdkit_2d_descriptors("CCO")
    """
    global _RDKit_DESC_LIST
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    values = {}
    if _RDKit_DESC_LIST is None:
        _RDKit_DESC_LIST = Descriptors.descList  # list of (name, func)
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

    Example:
        df_desc = calculate_descriptors_dataframe(df, smiles_col="SMILES")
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

    Example:
        violations = get_lipinski_violations("CCO")
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski, Crippen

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


# =============================
# Fingerprints
# =============================


def generate_morgan_fingerprints(
    smiles: str, radius: int = 2, n_bits: int = 2048
) -> Optional[np.ndarray]:
    """
    Generate Morgan (circular) fingerprints for a SMILES string.

    Args:
        smiles: Input SMILES string
        radius: Radius of the Morgan fingerprint (default: 2)
        n_bits: Number of bits in the fingerprint (default: 2048)

    Returns:
        Numpy array of fingerprint bits or None if invalid

    Example:
        fp = generate_morgan_fingerprints("CCO", radius=2, n_bits=2048)
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Generate Morgan fingerprint
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)

        # Convert to numpy array
        fp_array = np.array([int(b) for b in fp.ToBitString()], dtype=np.int8)

        return fp_array
    except Exception as e:
        print(f"Error generating fingerprint for SMILES {smiles}: {e}")
        return None


def generate_fmorgan_fingerprints_list(
    smiles_list: List[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> List[Optional[np.ndarray]]:
    """
    Generate Morgan fingerprints for a list of SMILES strings.

    Args:
        smiles_list: List of input SMILES strings
        radius: Radius of the Morgan fingerprint (default: 2)
        n_bits: Number of bits in the fingerprint (default: 2048)
    Returns:
        List of numpy arrays of fingerprint bits or None for invalid SMILES

    Example:
        fps = generate_fmorgan_fingerprints_list(["CCO", "c1ccccc1"])
    """
    fingerprints = []
    for smiles in smiles_list:
        fp = generate_morgan_fingerprints(smiles, radius, n_bits)
        fingerprints.append(fp)
    return fingerprints


def generate_maccs_fingerprints(
    smiles: str,
) -> Optional[np.ndarray]:
    """
    Generate MACCS keys fingerprints for a SMILES string.

    Args:
        smiles: Input SMILES string
    Returns:
        Numpy array of fingerprint bits or None if invalid

    Example:
        fp = generate_maccs_fingerprints("CCO")
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Generate MACCS keys fingerprint
        fp = AllChem.GetMACCSKeysFingerprint(mol)

        # Convert to numpy array
        fp_array = np.array([int(b) for b in fp.ToBitString()], dtype=np.int8)

        return fp_array
    except Exception as e:
        print(f"Error generating MACCS fingerprint for SMILES {smiles}: {e}")
        return None


def generate_fmaccs_fingerprints_list(
    smiles_list: List[str],
) -> List[Optional[np.ndarray]]:
    """
    Generate MACCS keys fingerprints for a list of SMILES strings.

    Args:
        smiles_list: List of input SMILES strings
    Returns:
        List of numpy arrays of fingerprint bits or None for invalid SMILES

    Example:
        fps = generate_fmaccs_fingerprints_list(["CCO", "c1ccccc1"])
    """
    fingerprints = []
    for smiles in smiles_list:
        fp = generate_maccs_fingerprints(smiles)
        fingerprints.append(fp)
    return fingerprints


def generate_fingerprints_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    radius: int = 2,
    n_bits: int = 2048,
    type: str = "morgan",
) -> pd.DataFrame:
    """
    Generate Morgan fingerprints for all SMILES in a dataframe.

    Args:
        df: Input dataframe with SMILES column
        smiles_column: Name of the column containing SMILES strings
        radius: Radius of the Morgan fingerprint (default: 2)
        n_bits: Number of bits in the fingerprint (default: 2048)

    Returns:
        Dataframe with fingerprint features as columns

    Example:
        fp_df = generate_fingerprints_dataframe(df, smiles_col="SMILES", type="morgan")
    """
    fingerprints = []
    valid_indices = []

    for idx, smiles in enumerate(df[smiles_col]):
        if type == "morgan":
            fp = generate_morgan_fingerprints(smiles, radius, n_bits)
            if fp is not None:
                fingerprints.append(fp)
                valid_indices.append(idx)
        elif type == "maccs":
            fp = generate_maccs_fingerprints(smiles)
            if fp is not None:
                fingerprints.append(fp)
                valid_indices.append(idx)
        else:
            raise ValueError(f"Unsupported fingerprint type: {type}")

    # Create dataframe with fingerprint columns
    if type == "morgan":
        fp_df = pd.DataFrame(
            fingerprints,
            columns=[f"MorganFP_{i}" for i in range(n_bits)],
            index=valid_indices,
        )
    elif type == "maccs":
        fp_df = pd.DataFrame(
            fingerprints,
            columns=[f"MACCS_{i}" for i in range(167)],
            index=valid_indices,
        )

    # ====== NOT IMPLEMENTED YET!!!!!!!!!! ======
    elif type == "fmorgan":
        fp_df = pd.DataFrame(
            fingerprints,
            columns=[f"FMorganFP_{i}" for i in range(n_bits)],
            index=valid_indices,
        )
    elif type == "fmaccs":
        fp_df = pd.DataFrame(
            fingerprints,
            columns=[f"FMACCS_{i}" for i in range(167)],
            index=valid_indices,
        )
    else:
        print(f"Unsupported fingerprint type: {type}. Using 'morgan' instead.")
        fp_df = pd.DataFrame(
            fingerprints,
            columns=[f"MorganFP_{i}" for i in range(n_bits)],
            index=valid_indices,
        )

    # Merge with original dataframe
    result_df = df.iloc[valid_indices].copy()
    result_df = pd.concat(
        [result_df.reset_index(drop=True), fp_df.reset_index(drop=True)], axis=1
    )

    print(f"Generated fingerprints for {len(result_df)} molecules")

    return result_df


def calculate_jaccard_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """
    Calculate Jaccard distance between two fingerprints.

    Args:
        fp1: First fingerprint
        fp2: Second fingerprint

    Returns:
        Jaccard distance (1 - Jaccard similarity)

    Example:
        d = calculate_jaccard_distance(fp1, fp2)
    """
    intersection = np.sum(np.logical_and(fp1, fp2))
    union = np.sum(np.logical_or(fp1, fp2))

    if union == 0:
        return 1.0

    jaccard_similarity = intersection / union
    return 1.0 - jaccard_similarity
