"""
Chemical alerts and simple rule-based flags.
No modeling. No scoring. No magic.
"""

from typing import Dict
import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski, Crippen, MolSurf


# -------------------------
# Helper functions
# -------------------------


def has_quaternary_ammonium(mol: Chem.Mol) -> bool:
    for atom in mol.GetAtoms():
        if (
            atom.GetAtomicNum() == 7
            and atom.GetFormalCharge() == 1
            and atom.GetDegree() == 4
        ):
            return True
    return False


def total_formal_charge(mol: Chem.Mol) -> int:
    return sum(atom.GetFormalCharge() for atom in mol.GetAtoms())


# -------------------------
# Rule-based alerts
# -------------------------


def lipinski_violations(mol: Chem.Mol) -> int:
    """
    Lipinski Rule of Five violations.
    Returns number of violations.
    """
    v = 0

    if Lipinski.HeavyAtomCount(mol) == 0:
        return np.nan

    if Chem.Descriptors.MolWt(mol) > 500:
        v += 1
    if Crippen.MolLogP(mol) > 5:
        v += 1
    if Lipinski.NumHDonors(mol) > 5:
        v += 1
    if Lipinski.NumHAcceptors(mol) > 10:
        v += 1

    return v


def veber_violation(mol: Chem.Mol) -> int:
    """
    Veber rule violation:
    - TPSA > 140
    - Rotatable bonds > 10
    """
    tpsa = MolSurf.TPSA(mol)
    rot = Lipinski.NumRotatableBonds(mol)

    return int(tpsa > 140 or rot > 10)


def charge_alerts(mol: Chem.Mol) -> Dict[str, int]:
    """
    Charge-related alerts.
    """
    return {
        "FormalChargeTotal": total_formal_charge(mol),
        "HasQuaternaryAmmonium": int(has_quaternary_ammonium(mol)),
        "HasMultipleCharges": int(abs(total_formal_charge(mol)) > 1),
    }


def size_alerts(mol: Chem.Mol) -> Dict[str, int]:
    """
    Size-related red flags.
    """
    mw = Chem.Descriptors.MolWt(mol)
    heavy = Lipinski.HeavyAtomCount(mol)

    return {
        "TooHeavy_MW600": int(mw > 600),
        "TooManyHeavyAtoms_60": int(heavy > 60),
    }


# -------------------------
# SMARTS-based alerts
# -------------------------

# Reactivity / toxicophores (minimal, explicit set)
SMARTS_ALERTS = {
    # Alkylating / electrophiles
    "AlkylHalide": "[CX4][Cl,Br,I]",
    "Epoxide": "[OX2r3][CX4r3][CX4r3]",
    "Aziridine": "[NX3r3][CX4r3][CX4r3]",
    "MichaelAcceptor": "[CX3]=[CX3][CX3](=O)",
    # Highly reactive groups
    "Isocyanate": "N=C=O",
    "Isothiocyanate": "N=C=S",
    "AcylHalide": "C(=O)[Cl,Br,I]",
    "SulfonylHalide": "S(=O)(=O)[Cl,Br,I]",
    # Redox / instability
    "Hydroquinone": "c1ccc(cc1O)O",
    "Quinone": "O=c1ccc(=O)cc1",
    # PAINS-like (very reduced subset, auditable)
    "Catechol": "c1ccc(c(c1)O)O",
    "Rhodanine": "C1(=S)NC(=O)CS1",
    "PhenylHydrazone": "NN=Cc1ccccc1",
}


def smarts_alerts(mol: Chem.Mol) -> dict:
    """
    Evaluate SMARTS-based structural alerts.
    Returns binary flags (0/1).
    """
    alerts = {}

    for name, smarts in SMARTS_ALERTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            alerts[name] = np.nan
            continue

        alerts[name] = int(mol.HasSubstructMatch(patt))

    return alerts


# -------------------------
# Covalent / reactive warheads (SMARTS)
# -------------------------

COVALENT_WARHEAD_SMARTS = {
    # Michael acceptors
    "MichaelAcceptor_Enone": "[CX3]=[CX3][CX3](=O)",
    "MichaelAcceptor_Enamide": "[CX3]=[CX3][NX3][CX3](=O)",
    # Epoxides / aziridines
    "Epoxide": "[OX2r3][CX4r3][CX4r3]",
    "Aziridine": "[NX3r3][CX4r3][CX4r3]",
    # Alkylating agents
    "AlkylHalide": "[CX4][Cl,Br,I]",
    "AllylHalide": "[CX3][CX3]=[CX3][Cl,Br,I]",
    # Acylating agents
    "AcylHalide": "C(=O)[Cl,Br,I]",
    "SulfonylHalide": "S(=O)(=O)[Cl,Br,I]",
    "Anhydride": "C(=O)OC(=O)",
    # Isocyanates / isothiocyanates
    "Isocyanate": "N=C=O",
    "Isothiocyanate": "N=C=S",
    # Activated carbonyls
    "AlphaHaloCarbonyl": "[CX3](=O)[CX4][Cl,Br,I]",
    "AlphaBetaUnsatCarbonyl": "[CX3]=[CX3]C(=O)",
    # Nitriles (weak but relevant)
    "Nitrile": "C#N",
    # Boron-based covalent warheads
    "BoronicAcid": "B(O)O",
    "BoronicEster": "B(O[CX4])O[CX4]",
    # Sulfur-based electrophiles
    "VinylSulfonamide": "S(=O)(=O)N[CX3]=[CX3]",
    "SulfonateEster": "S(=O)(=O)O[CX4]",
    # Disulfides (thiol exchange)
    "Disulfide": "S-S",
    # Activated heterocycles
    "BetaLactam": "C1C(=O)N[C,O]1",
    "Oxadiazole_Activated": "n1ncoc1",
}


def covalent_warhead_alerts(mol: Chem.Mol) -> dict:
    """
    Detect covalent/reactive functional groups using SMARTS.
    Returns binary flags (0/1).
    """
    alerts = {}

    for name, smarts in COVALENT_WARHEAD_SMARTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            alerts[name] = np.nan
            continue

        alerts[name] = int(mol.HasSubstructMatch(patt))

    return alerts


# -------------------------
# Structural core / scaffold alerts
# -------------------------

STRUCTURAL_CORE_SMARTS = {
    # Aromatic cores
    "Benzene": "c1ccccc1",
    "Naphthalene": "c1cccc2ccccc12",
    "Biphenyl": "c1ccccc1-c2ccccc2",
    # Heteroaromatic 5-membered
    "Pyrrole": "n1cccc1",
    "Imidazole": "n1cncc1",
    "Pyrazole": "n1nccc1",
    "Thiazole": "c1scnc1",
    "Oxazole": "c1ocnc1",
    # Heteroaromatic 6-membered
    "Pyridine": "n1ccccc1",
    "Pyrimidine": "n1cnccc1",
    "Pyridazine": "n1ncccc1",
    "Pyrazine": "n1ccncc1",
    # Fused heterocycles
    "Indole": "c1cc2ccccc2[nH]1",
    "Benzimidazole": "c1ccc2[nH]cnc2c1",
    "Benzothiazole": "c1ccc2scnc2c1",
    "Quinoline": "c1ccc2ncccc2c1",
    "Isoquinoline": "c1ccc2cccnc2c1",
    # Saturated heterocycles
    "Piperidine": "N1CCCCC1",
    "Piperazine": "N1CCNCC1",
    "Morpholine": "O1CCNCC1",
    "Thiophene": "c1ccsc1",
    "Tetrahydrofuran": "O1CCCC1",
    "Tetrahydropyran": "O1CCCCC1",
    # Bridged / special
    "Adamantane": "C1C2CC3CC(C2)CC(C1)C3",
}


def structural_core_alerts(mol: Chem.Mol) -> dict:
    """
    Detect common structural cores / scaffolds using SMARTS.
    Returns binary flags (0/1).
    """
    alerts = {}

    for name, smarts in STRUCTURAL_CORE_SMARTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            alerts[name] = np.nan
            continue

        alerts[name] = int(mol.HasSubstructMatch(patt))

    return alerts


# -------------------------
# Main API
# -------------------------


def calculate_alerts(smiles: str) -> Dict[str, int] | None:
    """
    Calculate chemical alerts for a SMILES string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    alerts = {}

    # Lipinski / Veber
    alerts["LipinskiViolations"] = lipinski_violations(mol)
    alerts["VeberViolation"] = veber_violation(mol)

    # Charge-related
    alerts.update(charge_alerts(mol))

    # Size-related
    alerts.update(size_alerts(mol))

    # SMARTS-based alerts
    alerts.update(smarts_alerts(mol))

    # Covalent warheads
    alerts.update(covalent_warhead_alerts(mol))

    # Structural core / scaffolds
    alerts.update(structural_core_alerts(mol))

    return alerts
