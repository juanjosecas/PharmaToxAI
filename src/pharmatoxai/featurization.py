from __future__ import annotations

"""
Feature generation utilities using RDKit, Mordred and PaDEL
(descriptors + fingerprints).
"""

import logging
import numpy as np
import pandas as pd
from typing import Iterable, List, Optional, TYPE_CHECKING, Any

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

if TYPE_CHECKING:
    from rdkit import Chem


# ==========================================================
# Internal utilities (NOT public API)
# ==========================================================

_RDKit_DESC_LIST = None


def _smiles_to_mol(smiles: Any):
    from rdkit import Chem

    if pd.isna(smiles):
        return None

    try:
        return Chem.MolFromSmiles(str(smiles))
    except Exception:
        return None


def smiles_to_mols(smiles_list: Iterable[str] | pd.Series) -> list[Any | None]:
    """
    Convert a list of SMILES strings into RDKit Mol objects.

    Invalid or unparsable SMILES are converted to None, preserving
    list order and index alignment with the input.

    This function is intended for internal preprocessing before
    descriptor or fingerprint calculation.
    Args:
        smiles_list: Iterable of SMILES strings.
    """
    return [_smiles_to_mol(smi) for smi in smiles_list]


def _merge_features(
    df_base: pd.DataFrame,
    df_feat: pd.DataFrame,
) -> pd.DataFrame:
    return pd.concat([df_base.copy(), df_feat.copy()], axis=1)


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
    - derived structural ratios and densities

    Returns:
        Dictionary {descriptor_name: value}
    """

    from rdkit.Chem import Lipinski, rdMolDescriptors

    if mol is None:
        raise ValueError("mol is None")

    n_atoms = mol.GetNumAtoms()
    n_heavy = Lipinski.HeavyAtomCount(mol)
    n_carbons = sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms())
    n_hetero = Lipinski.NumHeteroatoms(mol)
    n_aromatic = sum(a.GetIsAromatic() for a in mol.GetAtoms())
    total_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    n_positive_atoms = sum(a.GetFormalCharge() > 0 for a in mol.GetAtoms())
    n_negative_atoms = sum(a.GetFormalCharge() < 0 for a in mol.GetAtoms())
    positive_charge = sum(
        a.GetFormalCharge() for a in mol.GetAtoms() if a.GetFormalCharge() > 0
    )
    negative_charge = -sum(
        a.GetFormalCharge() for a in mol.GetAtoms() if a.GetFormalCharge() < 0
    )

    has_nr4 = any(
        a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1 and a.GetDegree() == 4
        for a in mol.GetAtoms()
    )

    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    rot = Lipinski.NumRotatableBonds(mol)
    ring_count = Lipinski.RingCount(mol)
    aromatic_rings = Lipinski.NumAromaticRings(mol)
    aliphatic_rings = Lipinski.NumAliphaticRings(mol)
    saturated_rings = Lipinski.NumSaturatedRings(mol)
    logP = rdMolDescriptors.CalcCrippenDescriptors(mol)[0]
    MR = rdMolDescriptors.CalcCrippenDescriptors(mol)[1]

    def _safe_div(num, den):
        return num / den if den else np.nan

    return {
        "AromaticAtomFraction": _safe_div(n_aromatic, n_atoms),
        "HeavyAtomFraction": _safe_div(n_heavy, n_atoms),
        "NumCarbonAtoms": n_carbons,
        "NumAromaticAtoms": n_aromatic,
        "CarbonAtomFraction": _safe_div(n_carbons, n_atoms),
        "HeteroatomFraction": _safe_div(n_hetero, n_atoms),
        "HeteroToCarbonRatio": _safe_div(n_hetero, n_carbons),
        "FormalChargeTotal": total_charge,
        "FormalChargeAbs": positive_charge + negative_charge,
        "NumPositiveAtoms": n_positive_atoms,
        "NumNegativeAtoms": n_negative_atoms,
        "NumChargedAtoms": n_positive_atoms + n_negative_atoms,
        "FormalChargeDensity": _safe_div(total_charge, n_heavy),
        "FormalChargeAbsDensity": _safe_div(positive_charge + negative_charge, n_heavy),
        "PositiveChargeTotal": positive_charge,
        "NegativeChargeTotal": negative_charge,
        "HasQuaternaryAmmonium": int(has_nr4),
        "HBA_HBD_Ratio": _safe_div(hba, hbd),
        "HBA_HeteroFraction": _safe_div(hba, n_hetero),
        "HBD_HeteroFraction": _safe_div(hbd, n_hetero),
        "RotatableBondFraction": _safe_div(rot, n_heavy),
        "TPSA_per_HeavyAtom": _safe_div(tpsa, n_heavy),
        "RingDensity": _safe_div(ring_count, n_heavy),
        "AromaticRingFraction": _safe_div(aromatic_rings, ring_count),
        "AliphaticRingFraction": _safe_div(aliphatic_rings, ring_count),
        "SaturatedRingFraction": _safe_div(saturated_rings, ring_count),
        "VeberViolation": int(rot > 10 or tpsa > 140),
        "logP": logP,
        "MR": MR,
    }


def calculate_2d_descriptors(smiles: str, custom_descriptors: bool = False) -> Optional[dict]:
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
        from rdkit import Chem
        from rdkit.Chem.AllChem import ComputeGasteigerCharges
        from rdkit.Chem import Descriptors, Lipinski, Crippen, MolSurf

        mol = _smiles_to_mol(smiles)
        if mol is None:
            return None
        gasteiger_charges = ComputeGasteigerCharges(mol)
        carges = [float(mol.GetAtomWithIdx(i).GetProp("_GasteigerCharge")) for i in range(mol.GetNumAtoms())]
        max_charge = max(carges) if carges else 0.0
        min_charge = min(carges) if carges else 0.0
        mean_charge = np.mean(carges) if carges else 0.0
        median_charge = np.median(carges) if carges else 0.0
        frac_fluorines = sum(a.GetAtomicNum() == 9 for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_chlorines = sum(a.GetAtomicNum() == 17 for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_bromines = sum(a.GetAtomicNum() == 35 for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_iodines = sum(a.GetAtomicNum() == 53 for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_sulfur = sum(a.GetAtomicNum() == 16 for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_nitrogens = sum(a.GetAtomicNum() == 7 for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_oxygens = sum(a.GetAtomicNum() == 8 for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_phenol = sum(a.GetAtomicNum() == 6 and a.GetIsAromatic() and any(n.GetAtomicNum() == 8 for n in a.GetNeighbors()) for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_anilines = sum(a.GetAtomicNum() == 6 and a.GetIsAromatic() and any(n.GetAtomicNum() == 7 for n in a.GetNeighbors()) for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        n_atoms = mol.GetNumAtoms()

        def _smarts_fraction(smarts: str) -> float:
            patt = Chem.MolFromSmarts(smarts)
            if patt is None or not n_atoms:
                return 0.0
            return len(mol.GetSubstructMatches(patt, uniquify=True)) / n_atoms

        frac_alcohols = _smarts_fraction("[OX2H][#6;!$(C=O)]")
        frac_ethers = _smarts_fraction("[OD2]([#6])[#6]")
        frac_ketones = _smarts_fraction("[#6][CX3](=O)[#6]")
        frac_aldehydes = _smarts_fraction("[CX3H1](=O)[#6]")
        frac_carboxylic_acids = _smarts_fraction("[CX3](=O)[OX2H1]")
        frac_amines = _smarts_fraction("[NX3;H2,H1,H0;!$(NC=O)][#6]")
        frac_amides = _smarts_fraction("[NX3][CX3](=O)[#6]")
        frac_sulfonamides = _smarts_fraction("[SX4](=O)(=O)[NX3]")
        frac_sulfonyls = _smarts_fraction("[SX4](=O)(=O)")
        frac_phosphates = _smarts_fraction("[PX4](=O)([OX2H,OX1-])([OX2H,OX1-])")
        frac_halides = frac_fluorines + frac_chlorines + frac_bromines + frac_iodines
        frac_heteroatoms = frac_sulfur + frac_nitrogens + frac_oxygens
        frac_conjugated = sum(a.GetIsAromatic() or any(n.GetIsAromatic() for n in a.GetNeighbors()) for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0
        frac_benzenes = sum(a.GetAtomicNum() == 6 and a.GetIsAromatic() and any(n.GetAtomicNum() == 6 and n.GetIsAromatic() for n in a.GetNeighbors()) for a in mol.GetAtoms()) / mol.GetNumAtoms() if mol.GetNumAtoms() else 0.0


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
            "NumValenceElectrons": Descriptors.NumValenceElectrons(mol),
            "MolMR": Crippen.MolMR(mol),
            "ExactMolWt": Descriptors.ExactMolWt(mol),
            "FormalCharge": Chem.GetFormalCharge(mol),
            "QuaternaryAmmonium": int(any(a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1 and a.GetDegree() == 4 for a in mol.GetAtoms())),
            "MaxGasteigerCharge": max_charge,
            "MinGasteigerCharge": min_charge,
            "MeanGasteigerCharge": mean_charge,
            "MedianGasteigerCharge": median_charge,
            "FractionFluorines": frac_fluorines,
            "FractionChlorines": frac_chlorines,
            "FractionBromines": frac_bromines,
            "FractionIodines": frac_iodines,
            "FractionSulfur": frac_sulfur,
            "FractionNitrogens": frac_nitrogens,
            "FractionOxygens": frac_oxygens,
            "FractionPhenol": frac_phenol,
            "FractionAnilines": frac_anilines,
            "FractionAlcohols": frac_alcohols,
            "FractionEthers": frac_ethers,
            "FractionKetones": frac_ketones,
            "FractionAldehydes": frac_aldehydes,
            "FractionCarboxylicAcids": frac_carboxylic_acids,
            "FractionAmines": frac_amines,
            "FractionAmides": frac_amides,
            "FractionSulfonamides": frac_sulfonamides,
            "FractionSulfonyls": frac_sulfonyls,
            "FractionPhosphates": frac_phosphates,
            "FractionHalides": frac_halides,
            "FractionHeteroatoms": frac_heteroatoms,
            "FractionConjugated": frac_conjugated,
            "FractionBenzenes": frac_benzenes,

        }
        if custom_descriptors:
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
    rdkit_all: bool = False,
) -> pd.DataFrame:
    """
    Calculate RDKit-based 2D molecular descriptors. 
    Limpia automáticamente filas que contengan el nombre de la columna como valor.
    """
    from rdkit import Chem
    rows, idxs = [], []

    # Iterar usando .items() para mantener el índice original de Pandas
    for idx, smi in df[smiles_col].items():
        # 1. Asegurar que smi sea un escalar. Si es una Serie por error, tomamos el primer valor.
        val = smi.iloc[0] if isinstance(smi, pd.Series) else smi
        
        # 2. Check de nulidad y contenido literal
        if pd.isna(val) or str(val).strip() == "" or str(val) == str(smiles_col):
            continue

        smi_str = str(val).strip()

        # 3. Validación RDKit
        mol = Chem.MolFromSmiles(smi_str)
        if mol is None:
            continue

        # Cálculo de descriptores
        desc = (
            calculate_all_rdkit_2d_descriptors(smi)
            if rdkit_all
            else calculate_2d_descriptors(smi)
        )
        
        if desc is not None:
            rows.append(desc)
            idxs.append(idx)

    if not rows:
        logger.warning("No se pudieron calcular descriptores para ninguna molécula.")
        return pd.DataFrame()

    desc_df = pd.DataFrame(rows, index=idxs)
    # Usamos loc para garantizar que el merge sea sobre las filas que sobrevivieron
    result = _merge_features(df.loc[idxs].copy(), desc_df)

    logger.info(f"RDKit descriptors calculated for {len(result)} molecules")
    return result

def calculate_custom_descriptors_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
) -> pd.DataFrame:
    """
    Calculate only the custom 2D descriptors for all valid SMILES in a dataframe.

    This is a lightweight option if you only want the additional custom descriptors
    without the standard RDKit set.

    Invalid SMILES are dropped. Row order is preserved for valid entries.

    Returns:
        DataFrame containing original columns plus custom descriptor features
        for valid molecules only.
    """

    rows, idxs = [], []

    for idx, smi in df[smiles_col].items():
        try:
            mol = _smiles_to_mol(smi)
            desc = calculate_custom_descriptors(mol) if mol is not None else None
        except Exception:
            desc = None

        if desc is not None:
            rows.append(desc)
            idxs.append(idx)

    desc_df = pd.DataFrame(rows, index=idxs)
    result = _merge_features(df.loc[idxs].copy(), desc_df)

    logger.info(f"Custom descriptors calculated for {len(result)} molecules")
    return result

# ==========================================================
# Mordred
# ==========================================================


def run_mordred(
        mols: List["Chem.Mol"],
        include_3d: bool = False,
        n_jobs: int = -1
) -> pd.DataFrame:
    """
    Compute Mordred molecular descriptors for a list of RDKit Mol objects.
    Invalid molecules (None) are skipped. 3D descriptors can be included
    if the molecules have 3D coordinates.
    Args:
        mols (List[Chem.Mol]): List of RDKit Mol objects.
        include_3d (bool): Whether to compute 3D descriptors.
        n_jobs (int): Number of parallel jobs (-1 for all cores).
    Returns:
        DataFrame of Mordred descriptors for valid molecules.
    """

    try:
        from mordred import Calculator, descriptors
    except ImportError:
        logger.error("mordred not installed.")
        return pd.DataFrame()

    valid_mols = [mol for mol in mols if mol is not None]
    if not valid_mols:
        return pd.DataFrame()

    # 1. Preparación de coordenadas 3D si es necesario
    if include_3d:
        logger.warning("Calculating 3D descriptors requires 3D coordinates and may be slow.")
        from rdkit.Chem import AllChem
        for mol in valid_mols:
            if mol.GetNumConformers() == 0:
                # ETKDG v3 es más robusto para moléculas pequeñas/fármacos
                res = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
                if res == -1:
                    logger.warning("3D embedding failed for a molecule. 3D Descriptors will be NaN.")

    # 2. Configuración única del calculador
    try:
        calc = Calculator(descriptors, ignore_3D=not include_3d)
        # n_jobs=-1 usa multiprocessing nativo de Mordred
        df = calc.pandas(valid_mols, n_jobs=n_jobs, quiet=True)

        # 3. Conversión masiva a numérico (Coerce errores de Mordred a NaN)
        df = df.apply(pd.to_numeric, errors="coerce")
        return df

    except Exception as exc:
        logger.error(f"mordred calculation failed: {exc}")
        return pd.DataFrame()

def calculate_mordred_dataframe(
        df: pd.DataFrame,
        smiles_col: str = "SMILES",
        include_3d: bool = False,
        nproc: int = 1,  # Changed default from 2 to 1 for stability
) -> pd.DataFrame:
    """
    Calculate Mordred descriptors for all valid SMILES in a dataframe.
    
    Note: nproc defaults to 1 (single-threaded) for stability.
          Set to >1 for parallelization if needed, but be aware of potential issues.
    """
    import time
    from rdkit import Chem
    from mordred import Calculator, descriptors

    start_time = time.time()

    # 1. Create mols while preserving original DataFrame index
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in df[smiles_col]]

    # 2. Identify valid rows
    valid_mask = [m is not None for m in mols]
    valid_mols = [m for m in mols if m is not None]

    if not valid_mols:
        logger.warning("No valid SMILES to calculate Mordred descriptors for.")
        return df.copy()

    # 3. Calculate descriptors only for valid ones
    try:
        calc = Calculator(descriptors, ignore_3D=not include_3d)
        # Use quiet=True to suppress Mordred output
        # nproc=1 is most stable; increase only if you know what you're doing
        mordred_df = calc.pandas(valid_mols, nproc=nproc, quiet=True)
    except Exception as e:
        logger.error(f"Mordred calculation failed: {e}")
        logger.warning("Returning DataFrame without Mordred descriptors")
        return df.copy()

    # 4. Enforce original indices for valid rows in the result
    mordred_df.index = df.index[valid_mask]

    # 5. Convert to numeric (coerce Mordred errors like 'division by zero' to NaN)
    try:
        mordred_df = mordred_df.apply(pd.to_numeric, errors="coerce")
    except Exception as e:
        logger.error(f"Error converting Mordred results to numeric: {e}")
        return df.copy()

    # 6. Merge with original DataFrame (only rows that survived)
    result = pd.concat([df[valid_mask], mordred_df], axis=1)

    elapsed = time.time() - start_time

    time_per_mol = elapsed / len(valid_mols)
    if include_3d:
        logger.info(f"Mordred 3D descriptors calculated for {len(result)} molecules in {elapsed:.1f}s ({time_per_mol:.2f}s/mol)")
    else:
        logger.info(f"Mordred descriptors calculated for {len(result)} molecules in {elapsed:.1f}s ({time_per_mol:.2f}s/mol)")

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

    base = df.iloc[padel_df.index].copy()
    padel_df = padel_df.copy()
    padel_df.index = base.index
    result = _merge_features(base, padel_df)
    logger.info(f"PaDEL descriptors calculated for {len(result)} molecules")
    return result


# ==========================================================
# Unified wrapper
# ==========================================================

def calculate_features(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    backend: str | List[str] = "rdkit2d",
    feature_list: List[str] = None,
    timeout: int | None = None,
    verbose: bool = True,
):
    """
    Unified feature-generation interface for molecular descriptors.

    Supports multiple backends:
        "rdkit2d", "rdkit_full", "mordred", "padel", "morgan", "maccs"

    Multiple backends can be combined. Feature names are prefixed
    per backend and collisions are explicitly rejected.
    
    Args:
        df: Input DataFrame with SMILES
        smiles_col: Column name containing SMILES strings
        backend: Backend(s) to use for featurization
        feature_list: Optional list to filter features (not used currently)
        timeout: Optional timeout in seconds per backend (not enforced yet)
        verbose: Print progress messages

    Returns:
        DataFrame with all requested features appended.
    """
    import time
    
    start_time = time.time()

    backends = [backend] if isinstance(backend, str) else backend
    
    supported = {"rdkit2d", "rdkit_full", "mordred", "padel", "morgan", "maccs"}

    if not set(backends).issubset(supported):
        raise ValueError(f"Unsupported backend(s): {backend}")

    #result_df = df.copy()
    # result_df no puede tener SMILES missing o inválidos, porque los backends no pueden manejar eso. En su lugar, cada backend se encargará de filtrar las filas que no pueda procesar, y al final se hará un merge de las características calculadas con el DataFrame original solo para las filas válidas.
    # entonces las filas con SMILES inválidos simplemente no tendrán características calculadas, pero no romperán el proceso.
    result_df = df.copy()
    existing_cols = set(result_df.columns)

    for b in backends:
        if verbose:
            print(f"[{b.upper()}] Starting feature calculation...")
        
        backend_start = time.time()
        
        try:
            if b == "rdkit2d":
                if verbose:
                    print("  → Calculating custom 2D descriptors from RDKit...")
                feat = calculate_descriptors_dataframe(result_df, smiles_col)
                new = feat.drop(columns=result_df.columns, errors="ignore")
                new = _prefix_columns(new, existing_cols, "RDKit_")
                count_descriptors = len(new.columns)
                logger.info(f"Calculated {count_descriptors} custom RDKit 2D descriptors")

            elif b == "rdkit_full":
                if verbose:
                    print("  → Calculating full RDKit descriptors...")
                feat = calculate_descriptors_dataframe(result_df, smiles_col, rdkit_all=True)
                new = feat.drop(columns=result_df.columns, errors="ignore")
                new = _prefix_columns(new, existing_cols, "RDKit_")
                count_descriptors = len(new.columns)
                logger.info(f"Calculated {count_descriptors} full RDKit descriptors")

            elif b == "mordred":
                if verbose:
                    print("  → Calculating Mordred descriptors (this may take a moment)...")
                feat = calculate_mordred_dataframe(result_df, smiles_col)
                new = feat.drop(columns=result_df.columns, errors="ignore")
                new = _prefix_columns(new, existing_cols, "Mordred_")
                count_descriptors = len(new.columns)
                logger.info(f"Calculated {count_descriptors} Mordred descriptors")

            elif b == "padel":
                if verbose:
                    print("  → Calculating PaDEL descriptors (this may take a moment, requires Java)...")
                feat = calculate_padel_dataframe(result_df, smiles_col)
                new = feat.drop(columns=result_df.columns, errors="ignore")
                new = _prefix_columns(new, existing_cols, "PaDEL_")
                count_descriptors = len(new.columns)
                logger.info(f"Calculated {count_descriptors} PaDEL descriptors")
            
            elif b == "morgan":
                if verbose:
                    print("  → Calculating Morgan fingerprints...")
                feat = generate_fingerprints_dataframe(result_df, smiles_col, fp_type="morgan")
                new = feat.drop(columns=result_df.columns, errors="ignore")
                #new = _prefix_columns(new, existing_cols, "MorganFP_")
                count_fps = len(new.columns)
                logger.info(f"Calculated {count_fps} Morgan fingerprint bits")
            
            elif b == "maccs":
                if verbose:
                    print("  → Calculating MACCS fingerprints...")
                feat = generate_fingerprints_dataframe(result_df, smiles_col, fp_type="maccs")
                new = feat.drop(columns=result_df.columns, errors="ignore")
                #new = _prefix_columns(new, existing_cols, "MACCSFP_")
                count_fps = len(new.columns)
                logger.info(f"Calculated {count_fps} MACCS fingerprint bits")

            result_df = _merge_features(result_df, new)
            existing_cols = set(result_df.columns)
            
            backend_elapsed = time.time() - backend_start
            if verbose:
                print(f"  ✓ {b.upper()} completed in {backend_elapsed:.2f}s")
                
        except Exception as e:
            backend_elapsed = time.time() - backend_start
            logger.error(f"Error during {b} featurization: {e}")
            if verbose:
                print(f"  ✗ {b.upper()} failed after {backend_elapsed:.2f}s: {e}")
            raise

    end_time = time.time()
    total_time = end_time - start_time
    logger.info(
        f"Features calculated using {backends} (total columns: {result_df.shape[1]}). "
        f"Time taken: {total_time:.1f}s ({total_time / len(result_df):.2f}s/mol)"
    )
    if verbose:
        print(f"\n✓ Featurization complete! Total time: {total_time:.2f}s")
        print(f"  Result shape: {result_df.shape}")
    
    return result_df



# ==========================================================
# Fingerprints
# ==========================================================


def generate_morgan_fingerprints(
    smiles: str, radius: int = 2, n_bits: int = 2048
) -> Optional[np.ndarray]:
    """
    Compute a binary Morgan fingerprint vector for a single SMILES string.

    Args:
        smiles: SMILES string of the molecule.
        radius: Circular radius for the Morgan algorithm (default 2).
        n_bits: Length of the bit vector (default 2048).

    Returns:
        Integer array of length n_bits, or None if the SMILES is invalid.
    """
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
    """
    Compute a binary MACCS keys fingerprint vector for a single SMILES string.

    Args:
        smiles: SMILES string of the molecule.

    Returns:
        Integer array of length 167 (one bit per MACCS key), or None if the SMILES is invalid.
    """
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
    fp_type: str = "morgan", 
) -> pd.DataFrame:
    """
    Generate binary molecular fingerprints for all valid SMILES
    in a dataframe.

    Args:
        df: DataFrame containing the SMILES column.
        smiles_col: Name of the column with SMILES strings.
        radius: Morgan radius (used only when fp_type is "morgan").
        n_bits: Fingerprint bit length (used only when fp_type is "morgan").
        fp_type: Fingerprint type to generate, either "morgan" or "maccs".

    Invalid SMILES are silently removed from the output.

    Returns:
        DataFrame with original columns plus fingerprint bit columns.
    """
    fps, idxs = [], []

    for idx, smi in df[smiles_col].items():
        fp = (
            generate_morgan_fingerprints(smi, radius, n_bits)
            if fp_type == "morgan"
            else generate_maccs_fingerprints(smi)
        )
        if fp is not None:
            fps.append(fp)
            idxs.append(idx)

    cols = (
        [f"MorganFP_{i}" for i in range(n_bits)]
        if fp_type == "morgan"
        else [f"MACCS_{i}" for i in range(167)]
    )

    fp_df = pd.DataFrame(fps, columns=cols, index=idxs)
    result = _merge_features(df.loc[idxs].copy(), fp_df)

    logger.info(f"Fingerprints generated for {len(result)} molecules")
    return result

# ==== Molfeat ====
def molfeatures(smiles, feature_type: List[str] = ["ecfp", "fcfp", "maccs", "pharmacophore_2d", "chemberta", "graphormer"], radius: int = 2, n_bits: int = 2048):
    """
    Calculate molfeat features for a single SMILES string.
    
    Supports multiple feature types: ecfp, fcfp, maccs, pharmacophore_2d, chemberta, graphormer
    
    Args:
        smiles: SMILES string
        feature_type: List of feature types to calculate
        radius: Fingerprint radius parameter
        n_bits: Fingerprint bit length
        
    Returns:
        dict of features or empty dict if calculation fails
        
    Raises:
        Exception if molfeat_featurization module is not available
    """
    try:
        from pharmatoxai.molfeat_featurization import (
            featurize_chemberta, 
            featurize_graphormer, 
            featurize_ecfp_molfeat, 
            featurize_fcfp_molfeat, 
            featurize_maccs_molfeat, 
            featurize_pharmacophore_2d, 
            available_molfeat_featurizers,
        )
    except ImportError as exc:
        logger.error(f"Cannot import molfeat_featurization module: {exc}")
        raise RuntimeError(f"Molfeat featurization module not available: {str(exc)[:100]}")

    features = {}
    
    # Validate SMILES
    if not smiles or not isinstance(smiles, str) or smiles.strip() == "":
        logger.debug(f"Invalid SMILES: '{smiles}'")
        return {}
    
    smiles_str = smiles.strip()
    
    for ft in feature_type:
        if ft not in available_molfeat_featurizers:
            logger.debug(f"Feature type '{ft}' is not in available_molfeat_featurizers")
            continue
        
        try:
            if ft == "ecfp":
                feat_dict = featurize_ecfp_molfeat(smiles_str, radius, n_bits)
            elif ft == "fcfp":
                feat_dict = featurize_fcfp_molfeat(smiles_str, radius, n_bits)
            elif ft == "maccs":
                feat_dict = featurize_maccs_molfeat(smiles_str)
            elif ft == "pharmacophore_2d":
                feat_dict = featurize_pharmacophore_2d(smiles_str)
            elif ft == "chemberta":
                feat_dict = featurize_chemberta(smiles_str)
            elif ft == "graphormer":
                feat_dict = featurize_graphormer(smiles_str)
            else:
                logger.debug(f"Feature type '{ft}' not implemented in molfeatures")
                continue
            
            if isinstance(feat_dict, dict):
                features.update(feat_dict)
            else:
                logger.debug(f"Feature type '{ft}' returned non-dict: {type(feat_dict)}")
                
        except Exception as exc:
            logger.debug(f"Failed to calculate {ft} for SMILES '{smiles_str[:30]}': {str(exc)[:60]}")
    
    return features

def calculate_molfeat_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    feature_type: List[str] = ["ecfp", "fcfp", "maccs", "pharmacophore_2d", "chemberta", "graphormer"],
    radius: int = 2,
    n_bits: int = 2048,
) -> pd.DataFrame:
    """
    Calculate molfeat features (embeddings, fingerprints, pharmacophore) for all SMILES.
    
    Robust calculation with detailed logging, error handling, and feature validation.
    
    Args:
        df: DataFrame containing SMILES strings
        smiles_col: Name of SMILES column
        feature_type: List of molfeat feature types to calculate
        radius: Radius parameter for fingerprint-based features
        n_bits: Bit length for fingerprint-based features
        
    Returns:
        DataFrame with original columns plus calculated molfeat features
    """
    import time
    
    start_time = time.time()
    rows, idxs = [], []
    featurization_log = []
    
    total_smiles = len(df)
    valid_count = 0
    failed_count = 0
    null_count = 0
    
    # =========================================================================
    # STEP 1: Validate input data
    # =========================================================================
    if smiles_col not in df.columns:
        raise ValueError(f"Column '{smiles_col}' not found in DataFrame")
    
    if not feature_type:
        raise ValueError("feature_type list cannot be empty")
    
    logger.info(f"Starting molfeat calculation with feature types: {feature_type}")
    print("\n" + "="*80)
    print("STEP: Calculate Molfeat Features")
    print("="*80)
    print(f"  Total molecules: {total_smiles}")
    print(f"  Feature types: {feature_type}")
    print(f"  Fingerprint params: radius={radius}, n_bits={n_bits}")
    
    # =========================================================================
    # STEP 2: Calculate features for each molecule
    # =========================================================================
    for idx, smi in df[smiles_col].items():
        # Handle null values
        if pd.isna(smi) or str(smi).strip() == "" or str(smi) == smiles_col:
            null_count += 1
            continue
        
        smi_str = str(smi).strip()
        
        try:
            feat = molfeatures(smi_str, feature_type, radius, n_bits)
            
            if isinstance(feat, dict) and feat:
                rows.append(feat)
                idxs.append(idx)
                valid_count += 1
            else:
                failed_count += 1
                
        except Exception as exc:
            failed_count += 1
            error_msg = str(exc)[:60] if str(exc) else "Unknown error"
            logger.debug(f"Featurization failed for index {idx} ('{smi_str[:30]}'): {error_msg}")
    
    # =========================================================================
    # STEP 3: Check if any features were calculated
    # =========================================================================
    if not rows:
        msg = f"No molfeat features calculated for any molecule (null: {null_count}, failed: {failed_count})"
        logger.warning(msg)
        print(f"\n  {msg}")
        featurization_log.append("  No valid features generated")
        return df.copy()
    
    # =========================================================================
    # STEP 4: Create feature DataFrame and merge
    # =========================================================================
    feat_df = pd.DataFrame(rows, index=idxs)
    n_features = len(feat_df.columns)
    
    # Validate feature columns
    n_unique_features = len(set(feat_df.columns))
    if n_unique_features < len(feat_df.columns):
        logger.warning("Duplicate feature columns detected in molfeat output")
    
    result = _merge_features(df.loc[idxs].copy(), feat_df)
    
    # =========================================================================
    # STEP 5: Validate result and log summary
    # =========================================================================
    elapsed = time.time() - start_time
    time_per_mol = elapsed / valid_count if valid_count > 0 else 0
    
    print("\n  Processing Summary:")
    print(f"    Successfully calculated: {valid_count} / {total_smiles}")
    print(f"    Failed or null: {failed_count + null_count} / {total_smiles}")
    print(f"    - Null/invalid SMILES: {null_count}")
    print(f"    - Calculation errors: {failed_count}")
    print("\n  Feature Information:")
    print(f"    Total features: {n_features}")
    print(f"    Final shape: {result.shape}")
    print(f"    Time elapsed: {elapsed:.2f}s ({time_per_mol:.3f}s/mol)")
    
    featurization_log.append(f"  Molfeat: {n_features} features from {valid_count} molecules")
    
    logger.info(
        f"Molfeat features calculated for {valid_count}/{total_smiles} molecules "
        f"({n_features} features) in {elapsed:.2f}s"
    )
    
    return result

# ==========================================================
# Public entry point for molecular features
# ==========================================================

def generate_features(
    data,
    backends="rdkit2d",
    *,
    smiles_col="SMILES",
    backend_options=None,
    include_input=False,
    output="dataframe",
):
    """Calculate one or more molecular representations using existing featurizers.

    Parameters
    ----------
    data : DataFrame, Series, iterable of str, or str
        Molecular SMILES. DataFrames can also carry xTB charge, UHF and
        solvent columns. A single string is treated as one molecule.
    backends : str or iterable of str
        Choose any of: rdkit2d, rdkit_full, rdkit_custom, morgan, maccs,
        mordred, padel, ecfp, fcfp, molfeat_maccs, molfeat_rdkit2d,
        pharmacophore_2d, chemberta, molfeat_chemberta, graphormer,
        transformer, xtb, alerts, opera_pka, morgan_chiral, deepchem_graph,
        pyg_graph, nitrosamine.
        ChemBERTa and transformer use Hugging Face directly; ecfp, fcfp,
        and the molfeat-prefixed backends use Molfeat, as do Graphormer
        and pharmacophore_2d.
    smiles_col : str
        SMILES column when data is a DataFrame.
    backend_options : dict, optional
        Keyword arguments for each backend, keyed by its name.
        For example {"morgan": {"radius": 3, "n_bits": 1024},
        "chemberta": {"device": "cuda", "batch_size": 16}}.
    include_input : bool
        Append features to the original data instead of returning just
        the numerical matrix. Only applies to dataframe output.
    output : {"dataframe", "blocks"}
        Dataframe concatenates numerical features in the requested order.
        Blocks returns a dictionary of separate numerical DataFrames,
        lists of graphs, or (token embeddings, attention mask) tuples
        for transformers with output="tokens", or the site-specific analysis
        records of the nitrosamine backend.

    Notes
    -----
    Original row order and index (even duplicate labels) are preserved.
    Invalid SMILES, missing dependencies and incomplete backend results
    raise errors rather than silently removing molecules or feature blocks.
    Descriptor-level missing values remain NaN for downstream cleaning.
    No scaling, imputation, feature selection or model fitting is performed.
    Optional packages/models are loaded only when their backend is selected.
    """
    from scipy import sparse

    supported = (
        "rdkit2d", "rdkit_full", "rdkit_custom", "morgan", "maccs",
        "mordred", "padel", "ecfp", "fcfp", "molfeat_maccs",
        "molfeat_rdkit2d", "pharmacophore_2d", "chemberta",
        "molfeat_chemberta", "graphormer", "transformer", "xtb",
        "deepchem_graph", "pyg_graph", "alerts", "opera_pka", "morgan_chiral",
        "nitrosamine",
    )
    names = [backends] if isinstance(backends, str) else list(backends)
    if not names or any(name not in supported for name in names):
        raise ValueError(f"Choose backends from: {', '.join(supported)}")
    if len(set(names)) != len(names):
        raise ValueError("Each backend may only be requested once.")
    options = {} if backend_options is None else backend_options
    if not isinstance(options, dict) or any(not isinstance(v, dict) for v in options.values()):
        raise ValueError("backend_options must map backend names to dictionaries.")
    if set(options) - set(names):
        raise ValueError("backend_options contains a backend that was not requested.")
    if output not in ("dataframe", "blocks"):
        raise ValueError("output must be 'dataframe' or 'blocks'.")
    if output == "blocks" and include_input:
        raise ValueError("include_input is only supported with dataframe output.")
    if output == "dataframe" and any(
        name in ("deepchem_graph", "pyg_graph", "nitrosamine")
        or (name in ("chemberta", "transformer")
            and options.get(name, {}).get("output") == "tokens")
        for name in names
    ):
        raise ValueError("Graphs, token tensors and nitrosamine records require output='blocks'.")

    if isinstance(data, pd.DataFrame):
        if not data.columns.is_unique:
            raise ValueError("Input DataFrame column names must be unique.")
        original = data.copy()
        smiles = original[smiles_col]
    elif isinstance(data, pd.Series):
        smiles = data.copy()
        original = smiles.to_frame(name=smiles_col)
    else:
        smiles = pd.Series([data] if isinstance(data, str) else list(data), dtype=object)
        original = smiles.to_frame(name=smiles_col)
    if smiles.empty:
        raise ValueError("Provide at least one SMILES.")

    # Legacy backends use pandas indices to join their results. A temporary
    # positional index keeps repeated compound IDs from multiplying rows.
    items = smiles.reset_index(drop=True).map(
        lambda value: value.strip() if isinstance(value, str) else None
    )
    mols = smiles_to_mols(items)
    invalid = [i for i, mol in enumerate(mols) if mol is None or not mol.GetNumAtoms()]
    if invalid:
        raise ValueError(f"Invalid or empty SMILES at row positions {invalid}.")
    source = items.to_frame(name="__input_smiles__")
    blocks = {}

    molfeat_names = {
        "ecfp": "ecfp",
        "fcfp": "fcfp",
        "molfeat_maccs": "maccs",
        "molfeat_rdkit2d": "rdkit_2d",
        "pharmacophore_2d": "pharm2d",
        "molfeat_chemberta": "chemberta",
        "graphormer": "graphormer",
    }

    for name in names:
        kwargs = dict(options.get(name, {}))
        try:
            if name in ("rdkit2d", "rdkit_full"):
                result = calculate_descriptors_dataframe(
                    source, "__input_smiles__", rdkit_all=name == "rdkit_full", **kwargs
                )
            elif name == "rdkit_custom":
                result = calculate_custom_descriptors_dataframe(source, "__input_smiles__", **kwargs)
            elif name in ("morgan", "maccs"):
                result = generate_fingerprints_dataframe(
                    source, "__input_smiles__", fp_type=name, **kwargs
                )
            elif name == "mordred":
                result = calculate_mordred_dataframe(source, "__input_smiles__", **kwargs)
            elif name == "padel":
                result = calculate_padel_dataframe(source, "__input_smiles__", **kwargs)
            elif name in molfeat_names:
                from pharmatoxai.molfeat_featurization import run_featurization
                result = run_featurization(items, molfeat_names[name], **kwargs)
            elif name in ("chemberta", "transformer"):
                from pharmatoxai.transformer_featurization import MolecularTransformer
                encoder = MolecularTransformer(**kwargs)
                if encoder.output == "tokens":
                    tokens, mask = encoder.transform_with_mask(items)
                    if tokens.ndim != 3 or mask.shape != tokens.shape[:2] or len(tokens) != len(items):
                        raise ValueError("Token embeddings or attention mask are misaligned.")
                    blocks[name] = (tokens, mask)
                    continue
                result = pd.DataFrame(
                    encoder.transform(items), columns=encoder.get_feature_names_out()
                )
            elif name == "xtb":
                from pharmatoxai.qm_featurization import calculate_xtb_features_dataframe

                # Only pass molecular inputs to xTB, not unrelated endpoints
                # or pre-existing features from the user's dataset.
                source_xtb = source.copy()
                for key in ("charge_col", "uhf_col", "solvent_col"):
                    col = kwargs.get(key)
                    if col is not None:
                        internal_col = f"__input_{key}__"
                        source_xtb[internal_col] = original[col].to_numpy()
                        kwargs[key] = internal_col
                kwargs.setdefault("keep_failed", True)
                result = calculate_xtb_features_dataframe(source_xtb, "__input_smiles__", **kwargs)
                if "xtb_status" in result and not result["xtb_status"].eq("ok").all():
                    failed = result.index[result["xtb_status"].ne("ok")].tolist()
                    raise ValueError(f"xTB failed at row positions {failed}; use its own function for diagnostics.")
                result = result.iloc[:, len(source_xtb.columns):].drop(
                    columns=["xtb_status", "xtb_error"], errors="ignore"
                )
            elif name == "alerts":
                from pharmatoxai.alerts import calculate_alerts_dataframe
                result = calculate_alerts_dataframe(source, "__input_smiles__", **kwargs)
            elif name == "opera_pka":
                from pharmatoxai.pka import add_opera_pka_features
                result = add_opera_pka_features(source, smiles_col="__input_smiles__", **kwargs)
                result = result.iloc[:, len(source.columns):].drop(
                    columns=["pka_status"], errors="ignore"
                )
            elif name == "morgan_chiral":
                from pharmatoxai.contrastive_learning import morgan_fingerprints
                arr = morgan_fingerprints(items, **kwargs)
                result = pd.DataFrame(arr, columns=[f"MorganFP_{i}" for i in range(arr.shape[1])])
            elif name == "nitrosamine":
                from pharmatoxai.nitrosamine import analyze_nitrosamine_list
                records = analyze_nitrosamine_list(items.tolist(), **kwargs)
                if len(records) != len(items) or any(not record["valid"] for record in records):
                    raise ValueError("Nitrosamine analysis failed or returned misaligned records.")
                blocks[name] = records
                continue
            elif name in ("deepchem_graph", "pyg_graph"):
                from pharmatoxai.graph_featurization import featurize_graphs, featurize_pyg
                fn = featurize_graphs if name == "deepchem_graph" else featurize_pyg
                graphs = fn(items, **kwargs)
                if len(graphs) != len(items):
                    raise ValueError("Graph output is misaligned.")
                blocks[name] = graphs
                continue

            if name in ("rdkit2d", "rdkit_full", "rdkit_custom", "morgan",
                        "maccs", "mordred", "padel"):
                result = result.iloc[:, len(source.columns):]

            if sparse.issparse(result):
                result = pd.DataFrame.sparse.from_spmatrix(result)
            if not isinstance(result, pd.DataFrame) or not result.shape[1]:
                raise ValueError("No features were generated; check backend dependencies and inputs.")
            if not result.index.equals(items.index):
                raise ValueError("Backend did not return one row per molecule in input order.")

            # PaDEL returns numeric values as strings. Other backends may
            # return None for unavailable descriptors (e.g. xTB).
            if name == "padel":
                result = result.replace({"NaN": np.nan, "nan": np.nan, "": np.nan})
            result = result.apply(pd.to_numeric, errors="raise")
            result.columns = [f"{name}__{col}" for col in result.columns]
            if not result.columns.is_unique:
                raise ValueError("Backend returned duplicate feature names.")
            result.index = original.index
            blocks[name] = result
        except Exception as exc:
            raise RuntimeError(f"Feature backend '{name}' failed: {exc}") from exc

    if output == "blocks":
        return blocks
    features = pd.concat(list(blocks.values()), axis=1)
    if include_input:
        collisions = original.columns.intersection(features.columns)
        if len(collisions):
            raise ValueError(f"Input already contains feature columns: {collisions.tolist()}")
        return pd.concat([original, features], axis=1)
    return features

# ==========================================================
# Metrics
# ==========================================================


def calculate_jaccard_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
    inter = np.sum(np.logical_and(fp1, fp2))
    union = np.sum(np.logical_or(fp1, fp2))
    return 1.0 if union == 0 else 1.0 - (inter / union)


# ==========================================================
# Fingerprint utility helpers
# ==========================================================


def fingerprint_bit_density(fp_df: pd.DataFrame) -> pd.Series:
    """
    Compute the fraction of non-zero (active) bits for each fingerprint row.

    High bit density may indicate overly broad fingerprints; low density
    may indicate sparse or very specific structures.

    Parameters:
        fp_df: DataFrame of binary fingerprint columns, as produced by
               generate_fingerprints_dataframe().

    Returns:
        Series of bit density values in [0.0, 1.0], indexed like the input.

    Example:
        fp_df = generate_fingerprints_dataframe(df, smiles_col="SMILES_clean")
        fp_cols = [c for c in fp_df.columns if c.startswith("MorganFP_")]
        density = fingerprint_bit_density(fp_df[fp_cols])
    """
    return fp_df.mean(axis=1)


def tanimoto_similarity_matrix(
    smiles_list: List[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> pd.DataFrame:
    """
    Compute a pairwise Tanimoto similarity matrix for a list of SMILES strings.

    Uses Morgan fingerprints for similarity calculation.
    Invalid SMILES receive NaN in all corresponding rows and columns.

    Parameters:
        smiles_list: List of SMILES strings.
        radius: Morgan fingerprint radius (default 2).
        n_bits: Fingerprint bit length (default 2048).

    Returns:
        Square DataFrame of pairwise Tanimoto similarities.
        Rows and columns are indexed by the input SMILES strings.

    Example:
        sim_matrix = tanimoto_similarity_matrix(["CCO", "c1ccccc1", "CC(=O)O"])
    """
    from rdkit.Chem import AllChem, DataStructs

    n = len(smiles_list)
    matrix = np.full((n, n), np.nan)

    mols = [_smiles_to_mol(smi) for smi in smiles_list]
    indexed_fps = []
    for i, mol in enumerate(mols):
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            indexed_fps.append((i, fp))

    for pos_i, (i, fp_i) in enumerate(indexed_fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp_i, [fp for _, fp in indexed_fps])
        for pos_j, (j, _) in enumerate(indexed_fps):
            matrix[i, j] = sims[pos_j]

    return pd.DataFrame(matrix, index=smiles_list, columns=smiles_list)


def tanimoto_stats(df_matrix):
    """
    Calcula estadísticas descriptivas de una matriz de Tanimoto NxN.
    Ignora la diagonal principal y el duplicado simétrico.
    """
    # Convertir a numpy para mayor velocidad
    matrix = df_matrix.values
    
    # Extraer índices del triángulo superior (k=1 excluye la diagonal)
    tri_idx = np.triu_indices_from(matrix, k=1)
    
    # Vector de similitudes únicas
    tanimoto_values = matrix[tri_idx]
    
    stats = {
        "mean": np.mean(tanimoto_values),
        "median": np.median(tanimoto_values),
        "std": np.std(tanimoto_values),
        "min": np.min(tanimoto_values),
        "max": np.max(tanimoto_values),
        "n_pairs": len(tanimoto_values)
    }
    
    return stats

def plot_tanimoto_distribution(tanimoto_matrix, mfp_radius, mfp_bits, eda_path=None, prefix_file=None, diversity_threshold=0.25, figsize=(7, 5)):
    import seaborn as sns
    # Extracción de datos (triángulo superior, sin diagonal)
    import matplotlib.pyplot as plt
    
    vals = tanimoto_matrix.values
    similarities = vals[np.triu_indices_from(vals, k=1)]
    mean_similarity = np.mean(similarities)
    median_similarity = np.median(similarities)

    # Interpretación de diversidad
    if mean_similarity < diversity_threshold:
        desc = "structurally diverse"
    else:
        desc = "structurally similar"
    
    print(f"Average pairwise Tanimoto similarity: {mean_similarity:.4f}")
    print(f"Median pairwise Tanimoto similarity: {median_similarity:.4f}")
    print(f"The dataset is {desc}.")

    # Visualización
    plt.figure(figsize=figsize)
    sns.histplot(
        similarities,
        bins=50,
        kde=True,
        color="#2c7fb8",
        edgecolor="white",
        linewidth=0.5,
        alpha=0.8,
    )

    # 97.5 percentil como umbral de diversidad
    diversity_threshold = np.percentile(similarities, 97.5)
    
    # Líneas de referencia
    plt.axvline(mean_similarity, color="red", linestyle="--", alpha=0.4, 
                label=f"Mean: {mean_similarity:.4f}")
    plt.axvline(median_similarity, color="orange", linestyle="--", alpha=0.7,
                label=f"Median: {median_similarity:.4f}")
    plt.axvline(diversity_threshold, color="green", linestyle=":", alpha=0.9, 
                label=f"Diversity Threshold ({diversity_threshold})")
    plt.axvspan(0, diversity_threshold, color="green", alpha=0.1, label="97.5% Diverse Region")

    plt.title(f"Pairwise Tanimoto (r={mfp_radius}, bits={mfp_bits})", 
              fontsize=14, fontweight="bold")
    plt.xlabel("Tanimoto Similarity", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.15, linestyle="--")
    
    plt.tight_layout()
    if eda_path and prefix_file:
        plt.savefig(f"{eda_path}/{prefix_file}_tanimoto_hist.png", dpi=150)
    plt.show()


# ==========================================================
# One-Hot Encoding utilities (robust, with missing value handling)
# ==========================================================


def _impute_missing_values(series: pd.Series, method: str = "mode") -> pd.Series:
    """
    Impute missing values in a pandas Series using the specified method.

    This function explicitly handles NaN values according to the chosen method.
    No values are modified silently; method choice is always explicit.

    Parameters:
        series: pandas.Series with potential NaN values.
        method: imputation strategy. Options:
            - 'mode': replace with most frequent value
            - 'mean': replace with arithmetic mean (numeric columns only)
            - 'median': replace with median (numeric columns only)
            - 'zero': replace with 0
            - 'forward_fill': forward-fill followed by backward-fill

    Returns:
        pandas.Series with missing values imputed.
    """
    series_copy = series.copy()
    missing_count = series_copy.isna().sum()

    if missing_count == 0:
        return series_copy

    if method == "mode":
        mode_value = series_copy.mode()
        if len(mode_value) > 0:
            series_copy = series_copy.fillna(mode_value[0])
        else:
            raise ValueError(f"No mode found for column {series.name}")

    elif method == "mean":
        if not pd.api.types.is_numeric_dtype(series_copy):
            raise ValueError(f"Cannot compute mean for non-numeric column {series.name}")
        mean_value = series_copy.mean()
        series_copy = series_copy.fillna(mean_value)

    elif method == "median":
        if not pd.api.types.is_numeric_dtype(series_copy):
            raise ValueError(f"Cannot compute median for non-numeric column {series.name}")
        median_value = series_copy.median()
        series_copy = series_copy.fillna(median_value)

    elif method == "zero":
        series_copy = series_copy.fillna(0)

    elif method == "forward_fill":
        series_copy = series_copy.fillna(method="ffill").fillna(method="bfill")

    else:
        raise ValueError(f"Unknown imputation method: {method}")

    return series_copy


def suggest_categorical_columns(
    df: pd.DataFrame,
    max_categories: int = 10,
    max_null_fraction: float = 0.5,
) -> dict:
    """
    Analyze a DataFrame and suggest which columns are candidates for one-hot encoding.

    Returns a detailed report examining cardinality, missingness, and data type
    for each column. Recommendations are explicit and auditable.

    Parameters:
        df: Input DataFrame to analyze.
        max_categories: Maximum number of unique values considered appropriate for OHE.
                       Columns exceeding this are flagged as high-cardinality.
        max_null_fraction: Maximum fraction of missing values tolerated for OHE.
                          Columns exceeding this are flagged as high-missingness.

    Returns:
        Dictionary with keys:
            - 'candidates': list of column names recommended for OHE
            - 'report': detailed DataFrame with analysis for each column
            - 'high_cardinality': columns with too many unique values
            - 'high_missingness': columns with too many missing values
    """
    report_data = []

    for col in df.columns:
        n_unique = df[col].nunique()
        n_missing = df[col].isna().sum()
        n_total = len(df)
        null_fraction = n_missing / n_total
        dtype = str(df[col].dtype)

        is_candidate = (
            n_unique <= max_categories
            and null_fraction <= max_null_fraction
            and n_unique > 1
        )

        reason = ""
        if n_unique > max_categories:
            reason = f"High cardinality ({n_unique} > {max_categories})"
        elif null_fraction > max_null_fraction:
            reason = f"High missingness ({null_fraction:.2%} > {max_null_fraction:.2%})"
        elif n_unique <= 1:
            reason = "No variation (only 1 unique value)"

        report_data.append({
            "column": col,
            "dtype": dtype,
            "n_unique": n_unique,
            "n_missing": n_missing,
            "null_fraction": null_fraction,
            "is_candidate": is_candidate,
            "reason": reason if not is_candidate else "Suitable for OHE",
        })

    report_df = pd.DataFrame(report_data)

    candidates = report_df[report_df["is_candidate"] == True]["column"].tolist()
    high_cardinality = report_df[report_df["column"].isin(
        df.columns[df.nunique() > max_categories]
    )]["column"].tolist()
    high_missingness = report_df[report_df["null_fraction"] > max_null_fraction]["column"].tolist()

    return {
        "candidates": candidates,
        "report": report_df.sort_values("n_unique"),
        "high_cardinality": high_cardinality,
        "high_missingness": high_missingness,
    }


def one_hot_encode(
    df: pd.DataFrame,
    columns: List[str],
    handle_missing: str = "drop",
    missing_indicator: bool = False,
) -> tuple:
    """
    Perform one-hot encoding on specified categorical columns with robust
    missing value handling.

    This function explicitly handles missing values and never silently
    modifies data. The encoded DataFrame and metadata are returned for
    full auditability.

    Parameters:
        df: Input DataFrame.
        columns: List of column names to one-hot encode.
        handle_missing: Strategy for handling NaN values before encoding:
            - 'drop': Drop rows containing NaN in the specified columns
            - 'mode': Impute NaN with the most frequent value
            - 'create_category': Treat NaN as a separate category "_MISSING"
        missing_indicator: If True, add binary indicators for rows that had
                          missing values in the original columns.

    Returns:
        Tuple of:
            - df_encoded: DataFrame with original columns replaced by OHE columns
            - metadata: Dictionary containing:
                - 'n_rows_original': Original number of rows
                - 'n_rows_after': Number of rows after handling missing
                - 'rows_dropped': Number of rows dropped (if handle_missing='drop')
                - 'ohe_columns': List of new one-hot encoded column names
                - 'missing_handled': Details on how each column's missing values were handled
    """
    df_work = df.copy()
    n_rows_original = len(df_work)
    metadata = {
        "n_rows_original": n_rows_original,
        "n_rows_after": None,
        "rows_dropped": 0,
        "ohe_columns": [],
        "missing_handled": {},
    }

    # Validate columns exist
    missing_cols = set(columns) - set(df_work.columns)
    if missing_cols:
        raise ValueError(f"Columns not found in DataFrame: {missing_cols}")

    # Handle missing values
    if handle_missing == "drop":
        rows_before = len(df_work)
        df_work = df_work.dropna(subset=columns)
        rows_dropped = rows_before - len(df_work)
        metadata["rows_dropped"] = rows_dropped
        for col in columns:
            metadata["missing_handled"][col] = "dropped"

    elif handle_missing == "mode":
        for col in columns:
            n_missing = df_work[col].isna().sum()
            if n_missing > 0:
                df_work[col] = _impute_missing_values(df_work[col], method="mode")
                metadata["missing_handled"][col] = f"imputed_mode (n_missing={n_missing})"
            else:
                metadata["missing_handled"][col] = "no_missing"

    elif handle_missing == "create_category":
        for col in columns:
            n_missing = df_work[col].isna().sum()
            df_work[col] = df_work[col].fillna("_MISSING")
            metadata["missing_handled"][col] = f"create_category (n_missing={n_missing})"

    else:
        raise ValueError(f"Unknown handle_missing strategy: {handle_missing}")

    metadata["n_rows_after"] = len(df_work)

    # Perform one-hot encoding
    df_encoded = pd.get_dummies(
        df_work,
        columns=columns,
        drop_first=False,
        dummy_na=False,
        dtype=int,
    )

    # Track new OHE column names
    new_cols = [c for c in df_encoded.columns if c not in df_work.columns]
    metadata["ohe_columns"] = new_cols

    # Add missing indicators if requested
    if missing_indicator and handle_missing != "drop":
        for col in columns:
            missing_col_name = f"{col}_was_missing"
            df_encoded[missing_col_name] = (df[col].isna()).astype(int)
            metadata["ohe_columns"].append(missing_col_name)

    return df_encoded, metadata
