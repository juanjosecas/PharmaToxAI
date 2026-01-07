"""
Feature generation utilities using RDKit, Mordred and PaDEL
(descriptors + fingerprints).
"""

from typing import Optional, List, TYPE_CHECKING
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

if TYPE_CHECKING:
    from rdkit import Chem


# ==========================================================
# Internal utilities (NOT public API)
# ==========================================================

_RDKit_DESC_LIST = None


def _smiles_to_mol(smiles: str):

     from rdkit import Chem
     try:
         return Chem.MolFromSmiles(smiles)
     except Exception:
        return None


def smiles_to_mols(smiles_list: List[str]):
    """
    Convert a list of SMILES strings into RDKit Mol objects.

    Invalid or unparsable SMILES are converted to None, preserving
    list order and index alignment with the input.

    This function is intended for internal preprocessing before
    descriptor or fingerprint calculation.
    Args:
        smiles_list (List[str]): List of SMILES strings.
    """
    return [_smiles_to_mol(smi) for smi in smiles_list]


def _merge_features(
    df_base: pd.DataFrame,
    df_feat: pd.DataFrame,
) -> pd.DataFrame:
    return pd.concat(
        [df_base.reset_index(drop=True), df_feat.reset_index(drop=True)],
        axis=1,
    )


def _prefix_columns(
    df_new: pd.DataFrame,
    existing_cols: set,
    prefix: str,
) -> pd.DataFrame:
    new_cols = {f"{prefix}{c}" for c in df_new.columns}
    collisions = new_cols & existing_cols
    if collisions:
        raise ValueError(f"Feature name collision detected: {sorted(collisions)}")

    df_new = df_new.copy()
    df_new.columns = [f"{prefix}{c}" for c in df_new.columns]
    return df_new


# ==========================================================
# RDKit descriptors
# ==========================================================


def calculate_custom_descriptors(mol) -> dict:
    """
    Compute custom 2D molecular descriptors not provided directly
    by RDKit's standard descriptor set.

    Assumes a sanitized 2D RDKit Mol object.

    The descriptors focus on:
    - aromaticity fraction
    - formal charge aggregation
    - presence of quaternary ammonium groups
    - simple Lipinski/Veber-derived rules

    Returns:
        Dictionary {descriptor_name: value}
    """

    from rdkit.Chem import Lipinski, rdMolDescriptors

    if mol is None:
        raise ValueError("mol is None")

    n_atoms = mol.GetNumAtoms()
    n_aromatic = sum(a.GetIsAromatic() for a in mol.GetAtoms())
    total_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())

    has_nr4 = any(
        a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1 and a.GetDegree() == 4
        for a in mol.GetAtoms()
    )

    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    rot = Lipinski.NumRotatableBonds(mol)

    return {
        "AromaticAtomFraction": n_aromatic / n_atoms if n_atoms else np.nan,
        "FormalChargeTotal": total_charge,
        "HasQuaternaryAmmonium": int(has_nr4),
        "HBA_HBD_Ratio": hba / hbd if hbd else np.nan,
        "VeberViolation": int(rot > 10 or tpsa > 140),
    }


def calculate_2d_descriptors(smiles: str) -> Optional[dict]:
    """
    Calculate a curated subset of common 2D RDKit molecular descriptors
    for a single SMILES string.

    The descriptor set is intentionally limited to:
    - basic physicochemical properties
    - Lipinski-related counts
    - ring and surface descriptors
    - molecular complexity metrics
    - additional custom descriptors

    Invalid SMILES return None and do not raise.

    Returns:
        dict of descriptor values, or None if SMILES is invalid
    """

    try:
        from rdkit.Chem import Descriptors, Lipinski, Crippen, MolSurf

        mol = _smiles_to_mol(smiles)
        if mol is None:
            return None

        desc = {
            "MolWt": Descriptors.MolWt(mol),
            "HeavyAtomMolWt": Descriptors.HeavyAtomMolWt(mol),
            "NumHeavyAtoms": Lipinski.HeavyAtomCount(mol),
            "NumAtoms": mol.GetNumAtoms(),
            "MolLogP": Crippen.MolLogP(mol),
            "NumHDonors": Lipinski.NumHDonors(mol),
            "NumHAcceptors": Lipinski.NumHAcceptors(mol),
            "NumRotatableBonds": Lipinski.NumRotatableBonds(mol),
            "NumAromaticRings": Lipinski.NumAromaticRings(mol),
            "NumAliphaticRings": Lipinski.NumAliphaticRings(mol),
            "NumSaturatedRings": Lipinski.NumSaturatedRings(mol),
            "RingCount": Lipinski.RingCount(mol),
            "TPSA": MolSurf.TPSA(mol),
            "LabuteASA": MolSurf.LabuteASA(mol),
            "NumHeteroatoms": Lipinski.NumHeteroatoms(mol),
            "FractionCsp3": Lipinski.FractionCSP3(mol),
            "BertzCT": Descriptors.BertzCT(mol),
            "NumValenceElectrons": Descriptors.NumValenceElectrons(mol),
            "MolMR": Crippen.MolMR(mol),
            "ExactMolWt": Descriptors.ExactMolWt(mol),
        }

        desc.update(calculate_custom_descriptors(mol))
        return desc

    except Exception as exc:
        logger.debug(f"RDKit descriptor failed for {smiles}: {exc}")
        return None


def calculate_all_rdkit_2d_descriptors(smiles: str) -> Optional[dict]:
    """
    Compute the full set of RDKit 2D descriptors for a SMILES string.

    All descriptors exposed in rdkit.Chem.Descriptors.descList
    are evaluated. Descriptor failures are set to NaN to avoid
    breaking downstream pipelines.

    Returns:
        dict {descriptor_name: value} or None if SMILES is invalid
    """

    global _RDKit_DESC_LIST
    from rdkit.Chem import Descriptors

    mol = _smiles_to_mol(smiles)
    if mol is None:
        return None

    if _RDKit_DESC_LIST is None:
        _RDKit_DESC_LIST = Descriptors.descList

    values = {}
    for name, func in _RDKit_DESC_LIST:
        try:
            values[name] = func(mol)
        except Exception:
            values[name] = np.nan

    return values


def calculate_descriptors_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    use_all_rdkit_descriptors: bool = False,
) -> pd.DataFrame:

    """
    Calculate RDKit-based 2D molecular descriptors for all valid SMILES
    in a dataframe.

    Invalid SMILES are dropped. Row order is preserved for valid entries.

    Args:
        use_all_rdkit_descriptors:
            If True, compute the full RDKit descriptor set.
            If False, compute the curated subset plus custom descriptors.

    Returns:
        DataFrame containing original columns plus descriptor features
        for valid molecules only.
    """
 
    rows, idxs = [], []

    for i, smi in enumerate(df[smiles_col]):
        desc = (
            calculate_all_rdkit_2d_descriptors(smi)
            if use_all_rdkit_descriptors
            else calculate_2d_descriptors(smi)
        )
        if desc is not None:
            rows.append(desc)
            idxs.append(i)

    desc_df = pd.DataFrame(rows, index=idxs)
    result = _merge_features(df.iloc[idxs].copy(), desc_df)

    logger.info(f"RDKit descriptors calculated for {len(result)} molecules")
    return result


# ==========================================================
# Mordred
# ==========================================================


def run_mordred(
    mols: List["Chem.Mol"],
    include_3d: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Calculate Mordred descriptors for a list of RDKit Mol objects.

    Any non-numeric or error-valued descriptor is coerced to NaN
    to ensure downstream ML compatibility.
    """
    try:
        from mordred import Calculator, descriptors
    except Exception as exc:
        logger.warning(f"mordred import failed: {exc}")
        return None

    valid_mols = [mol for mol in mols if mol is not None]
    if not valid_mols:
        return pd.DataFrame()

    try:
        calc = Calculator(descriptors, ignore_3D=not include_3d)
        df = calc.pandas(valid_mols)

        df = df.apply(lambda s: pd.to_numeric(s, errors="coerce"))

        return df

    except Exception as exc:
        logger.warning(f"mordred calculation failed: {exc}")
        return None


def calculate_mordred_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    include_3d: bool = False,
) -> pd.DataFrame:
    """
    Calculate Mordred descriptors for a dataframe of SMILES strings.

    Invalid SMILES are removed. Output rows correspond only to
    successfully parsed molecules.

    Returns:
        DataFrame with original columns plus Mordred descriptors.
    """

    mols = smiles_to_mols(df[smiles_col].tolist())
    mordred_df = run_mordred(mols, include_3d)

    if mordred_df is None or mordred_df.empty:
        logger.info("No Mordred descriptors calculated")
        return df.copy()

    idxs = [i for i, m in enumerate(mols) if m is not None]
    result = _merge_features(df.iloc[idxs].copy(), mordred_df)

    logger.info(f"Mordred descriptors calculated for {len(result)} molecules")
    return result


# ==========================================================
# PaDEL
# ==========================================================


def run_padel(smiles_list: List[str]) -> Optional[pd.DataFrame]:
    """
    Compute PaDEL molecular descriptors for a list of SMILES strings.

    PaDEL is executed via padelpy and requires a working Java runtime.
    Descriptor calculation failures for individual molecules are skipped.

    Returns:
        DataFrame of PaDEL descriptors indexed by valid SMILES positions,
        or None if padelpy is unavailable.
    """
    try:
        from padelpy import from_smiles
    except Exception as exc:
        logger.warning(f"padelpy import failed: {exc}")
        return None

    rows, idxs = [], []

    for i, smi in enumerate(smiles_list):
        try:
            try:
                desc = from_smiles(smi, fingerprints=False)
            except TypeError:
                desc = from_smiles(smi)
        except Exception:
            continue

        if isinstance(desc, list):
            desc = desc[0] if desc else None

        if isinstance(desc, dict):
            rows.append(desc)
            idxs.append(i)

    if not rows:
        return pd.DataFrame()

    df_desc = pd.DataFrame(rows)
    df_desc.index = idxs
    return df_desc


def calculate_padel_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
) -> pd.DataFrame:
    """
    Calculate PaDEL descriptors for all valid SMILES in a dataframe.

    Invalid or failed molecules are dropped silently.

    Returns:
        DataFrame with original columns plus PaDEL descriptors.
    """

    padel_df = run_padel(df[smiles_col].tolist())
    if padel_df is None or padel_df.empty:
        logger.info("No PaDEL descriptors calculated")
        return df.copy()

    result = _merge_features(df.iloc[padel_df.index].copy(), padel_df)
    logger.info(f"PaDEL descriptors calculated for {len(result)} molecules")
    return result


# ==========================================================
# Unified wrapper
# ==========================================================


# def calculate_features(
#     df: pd.DataFrame,
#     smiles_col: str = "SMILES",
#     backend: str | List[str] = "rdkit",
#     rdkit_all: bool = False,
#     mordred_3d: bool = False,
# ) -> pd.DataFrame:
#     """
#     Unified feature-generation interface for molecular descriptors.
# 
#     Supports multiple backends:
#         - "rdkit"   : curated or full RDKit descriptors
#         - "mordred" : Mordred descriptor set
#         - "padel"   : PaDEL descriptor set
# 
#     Multiple backends can be combined. Feature names are prefixed
#     per backend and collisions are explicitly rejected.
# 
#     Returns:
#         DataFrame with all requested features appended.
#     """
# 
#     backends = [backend] if isinstance(backend, str) else backend
#     supported = {"rdkit", "mordred", "padel"}
# 
#     if not set(backends).issubset(supported):
#         raise ValueError(f"Unsupported backend(s): {backend}")
# 
#     result_df = df.copy()
#     existing_cols = set(result_df.columns)
# 
#     for b in backends:
#         if b == "rdkit":
#             feat = calculate_descriptors_dataframe(result_df, smiles_col, rdkit_all)
#             new = feat.drop(columns=result_df.columns, errors="ignore")
#             new = _prefix_columns(new, existing_cols, "RDKit_")
# 
#         elif b == "mordred":
#             feat = calculate_mordred_dataframe(result_df, smiles_col, mordred_3d)
#             new = feat.drop(columns=result_df.columns, errors="ignore")
#             new = _prefix_columns(new, existing_cols, "Mordred_")
# 
#         elif b == "padel":
#             feat = calculate_padel_dataframe(result_df, smiles_col)
#             new = feat.drop(columns=result_df.columns, errors="ignore")
#             new = _prefix_columns(new, existing_cols, "PaDEL_")
# 
#         result_df = _merge_features(result_df, new)
#         existing_cols = set(result_df.columns)
# 
#     logger.info(
#         f"Features calculated using {backends} (total columns: {result_df.shape[1]})"
#     )
#     return result_df


# ==========================================================
# Fingerprints
# ==========================================================


def generate_morgan_fingerprints(
    smiles: str, radius: int = 2, n_bits: int = 2048
) -> Optional[np.ndarray]:
    from rdkit.Chem import AllChem

    mol = _smiles_to_mol(smiles)
    if mol is None:
        return None

    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.fromiter(fp.ToBitString(), dtype=np.int8)
    except Exception:
        return None


def generate_maccs_fingerprints(smiles: str) -> Optional[np.ndarray]:
    from rdkit.Chem import AllChem

    mol = _smiles_to_mol(smiles)
    if mol is None:
        return None

    try:
        fp = AllChem.GetMACCSKeysFingerprint(mol)
        return np.fromiter(fp.ToBitString(), dtype=np.int8)
    except Exception:
        return None


def generate_fingerprints_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    radius: int = 2,
    n_bits: int = 2048,
    type: str = "morgan",
) -> pd.DataFrame:
    """
    Generate binary molecular fingerprints for all valid SMILES
    in a dataframe.

    Supported types:
        - "morgan" : circular Morgan fingerprints
        - "maccs"  : MACCS keys

    Invalid SMILES are removed.

    Returns:
        DataFrame with original columns plus fingerprint bits.
    """
    fps, idxs = [], []

    for i, smi in enumerate(df[smiles_col]):
        fp = (
            generate_morgan_fingerprints(smi, radius, n_bits)
            if type == "morgan"
            else generate_maccs_fingerprints(smi)
        )
        if fp is not None:
            fps.append(fp)
            idxs.append(i)

    cols = (
        [f"MorganFP_{i}" for i in range(n_bits)]
        if type == "morgan"
        else [f"MACCS_{i}" for i in range(167)]
    )

    fp_df = pd.DataFrame(fps, columns=cols, index=idxs)
    result = _merge_features(df.iloc[idxs].copy(), fp_df)

    logger.info(f"Fingerprints generated for {len(result)} molecules")
    return result


# ==========================================================
# Metrics
# ==========================================================


def calculate_jaccard_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
    inter = np.sum(np.logical_and(fp1, fp2))
    union = np.sum(np.logical_or(fp1, fp2))
    return 1.0 if union == 0 else 1.0 - (inter / union)


# ==========================================================
# Lightweight descriptors for rapid EDA
# ==========================================================


def calculate_basic_descriptors_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
) -> pd.DataFrame:
    """
    Calculate a fixed set of 11 basic RDKit descriptors for rapid EDA.
    
    This is a lightweight alternative to calculate_2d_descriptors() for quick
    chemical space visualization and exploration. It computes a curated subset
    of commonly used molecular descriptors.
    
    Descriptors calculated:
        - MolWt: Molecular weight
        - LogP: Lipophilicity (Wildman-Crippen)
        - TPSA: Topological polar surface area
        - HBD: Hydrogen bond donors
        - HBA: Hydrogen bond acceptors
        - NumRings: Number of rings
        - NumRotBonds: Number of rotatable bonds
        - FracCSP3: Fraction of sp3 carbons
        - NumHeavyAtoms: Number of heavy atoms
        - FormalCharge: Total formal charge
        - AromaticProportion: Fraction of aromatic atoms
    
    Args:
        df: DataFrame with SMILES column
        smiles_col: Name of column containing SMILES strings
    
    Returns:
        DataFrame with original columns plus 11 descriptor columns
    
    Example:
        >>> df = pd.DataFrame({'SMILES': ['CCO', 'c1ccccc1']})
        >>> df_desc = calculate_basic_descriptors_dataframe(df)
        >>> df_desc.columns
        Index(['SMILES', 'MolWt', 'LogP', 'TPSA', 'HBD', 'HBA', 'NumRings',
               'NumRotBonds', 'FracCSP3', 'NumHeavyAtoms', 'FormalCharge',
               'AromaticProportion'], dtype='object')
    
    Note:
        This function is optimized for speed over completeness. For comprehensive
        descriptor calculation, use calculate_2d_descriptors() or
        calculate_all_rdkit_2d_descriptors() instead.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski
    
    if smiles_col not in df.columns:
        raise ValueError(f"Column '{smiles_col}' not found in DataFrame")
    
    def _calc_descriptors(smiles):
        """Calculate descriptors for a single SMILES string."""
        if pd.isna(smiles):
            return {k: np.nan for k in _BASIC_DESCRIPTOR_NAMES}
        
        try:
            mol = Chem.MolFromSmiles(str(smiles))
            if mol is None:
                return {k: np.nan for k in _BASIC_DESCRIPTOR_NAMES}
            
            # Calculate formal charge
            formal_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
            
            # Calculate aromatic proportion
            num_heavy = rdMolDescriptors.CalcNumHeavyAtoms(mol)
            if num_heavy == 0:
                aromatic_prop = 0.0
            else:
                num_aromatic = sum(int(atom.GetIsAromatic()) for atom in mol.GetAtoms())
                aromatic_prop = num_aromatic / num_heavy
            
            return {
                "MolWt": Descriptors.MolWt(mol),
                "LogP": Crippen.MolLogP(mol),
                "TPSA": rdMolDescriptors.CalcTPSA(mol),
                "HBD": Lipinski.NumHDonors(mol),
                "HBA": Lipinski.NumHAcceptors(mol),
                "NumRings": rdMolDescriptors.CalcNumRings(mol),
                "NumRotBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
                "FracCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
                "NumHeavyAtoms": num_heavy,
                "FormalCharge": formal_charge,
                "AromaticProportion": aromatic_prop,
            }
        except Exception:
            return {k: np.nan for k in _BASIC_DESCRIPTOR_NAMES}
    
    # Calculate descriptors for all SMILES
    descriptors_list = df[smiles_col].apply(_calc_descriptors).tolist()
    descriptors_df = pd.DataFrame(descriptors_list, index=df.index)
    
    # Merge with original DataFrame
    result = pd.concat([df, descriptors_df], axis=1)
    
    logger.info(f"Calculated 11 basic descriptors for {len(result)} molecules")
    return result


# Constant for basic descriptor names
_BASIC_DESCRIPTOR_NAMES = [
    "MolWt", "LogP", "TPSA", "HBD", "HBA",
    "NumRings", "NumRotBonds", "FracCSP3",
    "NumHeavyAtoms", "FormalCharge", "AromaticProportion"
]
