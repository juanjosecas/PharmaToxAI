"""
Chemical alerts and simple rule-based flags.
No modeling. No scoring. No magic.
"""

import warnings
import numpy as np
from typing import Dict, Any
warnings.filterwarnings("ignore", category=DeprecationWarning)

# -------------------------
# Helper functions
# -------------------------


def has_quaternary_ammonium(mol) -> bool:

    """
    Detect quaternary ammonium groups (N+ with 4 substituents).
    Returns True if at least one quaternary ammonium is found.

    Quatternary ammonium groups are important in medicinal chemistry
    due to their permanent positive charge, which can influence
    solubility, membrane permeability, and interactions with biological targets.
    They are commonly found in drugs such as muscle relaxants and antiseptics.

    Note: This is a simple implementation and may not cover all edge cases.

    Example:
        flag = has_quaternary_ammonium(mol)

    """
    import rdkit.Chem as Chem

    for atom in mol.GetAtoms():
        if (
            atom.GetAtomicNum() == 7
            and atom.GetFormalCharge() == 1
            and atom.GetDegree() == 4
        ):
            return True
    return False


def total_formal_charge(mol) -> int:
    """
    Sum formal charges across all atoms in the molecule.

    Example:
        charge = total_formal_charge(mol)
    """
    return sum(atom.GetFormalCharge() for atom in mol.GetAtoms())


# -------------------------
# Rule-based alerts
# -------------------------


def lipinski_violations(mol) -> int:
    """
    Lipinski Rule of Five violations.

    Lipinski's Rule of Five is a set of guidelines for evaluating the drug-likeness of a compound. It suggests that, in general, an orally active drug should not violate more than one of the following
    
    Rules:
    - Molecular weight <= 500
    - LogP <= 5
    - H-bond donors <= 5
    - H-bond acceptors <= 10 
    
    If no heavy atoms, returns np.nan.

    Example:
        v = lipinski_violations(mol)
    """

    from rdkit.Chem import Crippen, Descriptors, Lipinski, MolSurf


    v = 0

    if Lipinski.HeavyAtomCount(mol) == 0:
        return np.nan

    if Descriptors.MolWt(mol) > 500:
        v += 1
    if Crippen.MolLogP(mol) > 5:
        v += 1
    if Lipinski.NumHDonors(mol) > 5:
        v += 1
    if Lipinski.NumHAcceptors(mol) > 10:
        v += 1

    return v


def veber_violation(mol) -> int:
    """
    Veber rule violation:
    - TPSA > 140
    - Rotatable bonds > 10

    Veber's rules focus on molecular flexibility and polar surface area, which are important factors influencing oral bioavailability. According to Veber's criteria, compounds with a topological polar surface area (TPSA) greater than 140 Å² or more than 10 rotatable bonds are less likely to be orally bioavailable.

    Returns 1 if violation occurs, else 0.

    Example:
        v = veber_violation(mol)

    """
    from rdkit.Chem import Lipinski, MolSurf
    tpsa = MolSurf.TPSA(mol)
    rot = Lipinski.NumRotatableBonds(mol)

    return int(tpsa > 140 or rot > 10)


def charge_alerts(mol) -> Dict[str, int]:
    """
    Charge-related alerts.

    Returns:
    - FormalChargeTotal: total formal charge of the molecule
    - HasQuaternaryAmmonium: 1 if quaternary ammonium present, else 0. Redundant  with has_quaternary_ammonium() I know
    - HasMultipleCharges: 1 if total formal charge magnitude > 1, else 0

    Example:
        alerts = charge_alerts(mol)
    """
    total_charge = total_formal_charge(mol)
    return {
        "FormalChargeTotal": total_charge,
        "HasQuaternaryAmmonium": int(has_quaternary_ammonium(mol)),
        "HasMultipleCharges": int(abs(total_charge) > 1),
    }


def size_alerts(mol) -> Dict[str, int]:
    """
    Size-related red flags. Size can impact ADMET properties. Not necessarily bad, but worth noting. Probably if violates Lipinski too.

    Maybe for large molecules we should consider other rulesets (beyond Lipinski) like the ones for macrocycles or peptides?

    Returns:
    - TooHeavy_MW600: 1 if molecular weight > 600, else 0
    - TooManyHeavyAtoms_60: 1 if heavy atom count > 60, else 0

    Example:
        alerts = size_alerts(mol)
    """
    from rdkit import Chem
    from rdkit.Chem import Lipinski
    mw = Chem.Descriptors.MolWt(mol)
    heavy = Lipinski.HeavyAtomCount(mol)

    return {
        "TooHeavy_MW600": int(mw > 600),
        "TooManyHeavyAtoms_60": int(heavy > 60),
    }


# -------------------------
# SMARTS-based alerts
# -------------------------

"""
Structural alerts or "toxicophores" are substructures found in chemicals that are highly correlated with 
undesirable properties typically associated with human or environmental toxicity. 
A number of studies over the past 20 years have provided descriptions of individual chemical substructures 
associated with particular pharmacological endpoints, typically in the format of a Daylight SMARTS description. 
Moreover when such substructures are used to filter medicinally unfriendly compounds out of the 
drug discovery pipeline, a significant reduction in compound failure rates in the clinic has been observed. 
For a comprehensive and freely accessible source of structural alerts please go to the OCHEM toxalerts database.

ToxAlerts: A Web Server of Structural Alerts for Toxic Chemicals and Compounds with Potential Adverse Reactions
Iurii Sushko, Elena Salmina, Vladimir A. Potemkin, Gennadiy Poda, and Igor V. Tetko
Journal of Chemical Information and Modeling 2012 52 (8), 2310-2316

"""

# Reactivity / toxicophores
# Note: This is a simplified and auditable set of SMARTS alerts.
# More comprehensive sets exist (e.g., PAINS, Brenk, etc.)
# but they can be controversial and may lead to over-filtering.
# retrieved from: https://chembl.gitbook.io/surechembl/chemical-search/smarts-search
 

SMARTS_ALERTS = {
    # --- Nuevos / Manuales (Alkylating, Redox, PAINS) ---
    "AlkylHalide": "[CX4][Cl,Br,I]",
    "Epoxide_Sub": "[OX2r3][CX4r3][CX4r3]",
    "Aziridine_Sub": "[NX3r3][CX4r3][CX4r3]",
    "MichaelAcceptor": "[CX3]=[CX3][CX3](=O)",
    "Isocyanate": "N=C=O",
    "Isothiocyanate": "N=C=S",
    "AcylHalide": "C(=O)[Cl,Br,I]",
    "SulfonylHalide": "S(=O)(=O)[Cl,Br,I]",
    "Hydroquinone": "c1ccc(cc1O)O",
    "Quinone": "O=c1ccc(=O)cc1",
    "Catechol": "c1ccc(c(c1)O)O",
    "Rhodanine": "C1(=S)NC(=O)CS1",
    "PhenylHydrazone": "NN=Cc1ccccc1",
    "2,2-dimethyl-4,5-dicarboxy-dithiole": "C1(C)(C)SC(C(=O)O)=C(C(=O)O)S1",
    "2,3,4_trihydroxyphenyl": "c([OH])c([OH])c([OH])",
    "2,3,5_trihydroxyphenyl": "c([OH])c([OH])cc([OH])",
    "acid_anhydrides": "C(=O)OC(=O)",
    "acid_halides": "[S,C](=[O,S])[F,Br,Cl,I]",
    "Acridine": "c1c2cc4ccccc4nc2ccc1",
    "Active_Phosphate": "P(=S)([OH1,O$(O[#6])])([OH1,O$(O[#6])])[S,O]",
    "acyl_cyanide": "C(=O)-C#N",
    "Adjacent_Ring_Double_Bonds": "[*;R]=[*;R]=[*;R]",
    "Aldehyde": "[#6][C!H0]=O",
    "Aliphatic_Triflate": "COS(=O)(=O)C(F)(F)F",
    "AlkylEnamine": "[C;H1$(C([#6;!$(C=O)])),H0$(C([#6;!$(C=O)])[#6;!$(C=O)])]=[CH1]!@N([#6;!$(C(=O))])[#6;!$(C(=O))]",
    "Allene": "*=C=*",
    "Alpha_Halo_Carbonyl": "[C;!$(C[N])](=O)!@[C;h1,h2;H1,H2][F,Cl,Br,I]",
    "amidotetrazole": "c1nnnn1C=O",
    "Amino_Naphtalimide": "c1(N)ccc(C(=O)NC3(=O))c(c3ccc2)c21",
    "Aminonitrile": "NC#N",
    "Anhydride": "[#6]C(=O)OC(=O)[#6]",
    "Any_Carbazide": "O=*N=[N+]=[N-]",
    "aromatic_azides": "cN=N=N",
    "Azanitrone": "N=[N+]([O-])C",
    "azoalkanals": "[N;R0]=[N;R0]CC=O",
    "Azoberzene": "c1ccccc1[N!r]=[N!r]c2ccccc2",
    "Azocyanamide": "[N;R0]=[N;R0]C#N",
    "b-Carbonyl_Quaternary_Nitrogen": "C(=O)CC[N+,n+]",
    "benzylic_quaternary_nitrogen": "cC[N+,NX4]",
    "beta-carbonyl_quaternary_nitrogen": "C(=O)C[N+,n+,NX4,nX4]",
    "Beta-Fluoro-ethyl-ON": "[C;H2$(CF),H1$(C(F)F)]!@[CH2][N,O]",
    "biotin_analogue": "C12C(NC(N1)=O)CSC2",
    "carbazides": "C(=O)N=N=N",
    "carbodiimides": "N=C=N",
    "CCl3-CHO_releasing": "C(Cl)(Cl)(Cl)C([O,S])[NX3]",
    "Chloramidine": "[Cl]C([C&R0])=N",
    "Conjugated_Dithioether": "SC(=[!r])S",
    "Crown_Ether_12CRO4": "O1CCOCCOCCOCC1",
    "Crown_Ether_15CRO5": "O1CCOCCOCCOCCOCC1",
    "Crown_Ether_16CRO6": "O1CCOCCOCCOCCOCCOCC1",
    "crown_ethers": "[O;R1][C;R1][C;R1][O;R1][C;R1][C;R1][O;R1]",
    "cyanamide": "N[CH2]C#N",
    "Cyanophosphonate": "P(OCC)(OCC)(=O)C#N",
    "Cyanohydrin": "N#CC[OH1]",
    "di_and_triphosphates": "P(=O)([OH])OP(=O)[OH]",
    "Diacetylene": "C#CC#C",
    "Diazoalkane": "C=[N+]=[N-]",
    "Diazonium_Salt": "[N+]#N",
    "Diene": "C!@=[CH1]-C!@=[CH1]-[CX3](=O)",
    "Dinitrobenzene_1": "c1c([N+](=O)[O-])c([N+](=O)[O-])ccc1",
    "Dinitrobenzene_2": "c1c([N+](=O)[O-])ccc([N+](=O)[O-])c1",
    "Dinitrobenzene_3": "c1c([N+](=O)[O-])cc([N+](=O)[O-])cc1",
    "disulfides": "[SX2][SX2]",
    "Dithiocarbamate": "NC(=S)S",
    "Dithiole-2-thione": "S1SC=CC1=S",
    "Dithiole-3-thione": "S1C=CSC1=C",
    "Dithiomethylene_acetal": "S[C;!$(C=*)]S",
    "Enyne": "C=!@CC#C",
    "epoxides_thioepoxides_aziridines": "C1[O,S,N]C1",
    "ester_of_HOBT": "C(=O)Onnn",
    "Flavin": "c1cccc(NC(=NC(=[N,S,O])NC(=O)3)C3=N2)c12",
    "Fluorescein": "c1cc(O)cc(OC(=CC(=O)C=C3)C3=C2)c12",
    "Fluorinated_Carbon_1": "C(C(CF)F)F",
    "Fluorinated_Carbon_2": "C(C(F)F)(F)F",
    "four_member_lactones": "C1(=O)OCC1",
    "geminal_amines": "[NH1;!r][CX4][NH1;!r]",
    "geminal_dinitriles": "N#CCC#N",
    "halo-pyridine_diazoles_triazoles": "[Cl,Br,I]c1[c,n][c,n][c,n][c,n]n1",
    "hydrazothiourea": "N=NC(S)N",
    "Imidazolium": "c1[n+]([#6])ccn1([#6])",
    "Imine2": "[#6,#8,#16]-[CH1]=[NH1]",
    "imines_not_ring": "[#6][C;R0](=[N;R0,O0])[#6]",
    "isocyanates_isothiocyanates": "N=C=[S,O]",
    "isonitrile": "[N+]#[C-]",
    "ketene": "C=C=O",
    "Lawesson_Reagent_Derivatives": "P(=S)(S)S",
    "methylidene-1,3-dithiole": "S1C=CSC1=S",
    "Michael_Phenyl_Ketone": "c1ccccc1C(=O)C=!@CC(=O)!@*",
    "N-halo": "[NX3,NX4][F,Cl,Br,I]",
    "Nitrobenz-azadiazole_1": "c1ccc(n[o,s]n2)c2c1[N+](=O)[O-]",
    "Nitrobenz-azadiazole_2": "c1c([N+](=O)[O-])cc(n[o,s]n2)c2c1",
    "nitrosamine": "N-[N;X2](=O)",
    "nitroso": "[N&D2](=O)",
    "noname": "N1=C[S,NH1]C(=[C,N,P][C,N,O,P])C1(=O)",
    "N-Oxide_aliphatic": "[N+!$(N=O)][O-X1]",
    "N-S_not_sulfonamides": "[#6][S;O0][N;H0]",
    "Orthoester": "C(O)(O)[OH]",
    "o-tertbutylphenol": "c1c([OH1])c(C(C)(C)C)ccc1",
    "Oxobenzothiepine": "C1(=O)C=CCSC=C1",
    "P_or_S_Halides": "[P,S][Cl,Br,F,I]",
    "p-Aminoaryl_diazo": "Nc1aaa(N!@=N)aa1",
    "PCP": "PCP",
    "paranitrophenyl_esters": "C(=O)Oc1ccc(N(=O)=O)cc1",
    "pentahalophenyl": "c1c([F,Cl])c([F,Cl])c([F,Cl])c([F,Cl])c1([F,Cl])",
    "pentafluorophenyl_esters": "C(=O)Oc1c(F)c(F)c(F)c(F)c1(F)",
    "peroxide": "[#8]~[#8]",
    "Phenanthrene": "c12cccc3c1c4c(cc3)cccc4cc2",
    "phosphonate_esters": "[#6]P(=O)(~O)O[#6]",
    "phosphoramides": "NP(=O)(N)N",
    "phosphorane": "C=P",
    "Phosphorus_Halide": "[S,P][F,Cl,Br,I]",
    "Polyene": "C=!@CC=!@C",
    "polyenes": "C=CC=CC=CC=C",
    "polyene_chain_between_aromatics": "cC=CC=CC=Cc",
    "polyines": "CC#CC#CC",
    "Polynuclear_Aromatic_1": "c1cccc(cc(cccc2)c2c3)c13",
    "Polynuclear_Aromatic_2": "c1cccc(c(cccc2)c2cc3)c13",
    "Polysulfide": "*[SX2][SX2][SX2]*",
    "Sulphur_Halide": "[#16][F,Cl,Br,I]",
    "pyrene_fragments": "c1c2cccc3c2c4c(cc3)cccc4c1",
    "Pyrylium": "c1ccc[o+]c1",
    "reactive_carbonyls_1": "[C;!r](=[O,S])[S;!r]",
    "reactive_carbonyls_2": "[C;!r](=[O,S])[CX2;!r][F,Br,Cl]",
    "Ring_Triple_Bond": "[C,c;R]#[C,c;R]",
    "S=N_not_ring": "[S;R0]=[N;R0]",
    "Sulfonate_Ester": "O=[SX4](=O)OC",
    "sulfonyl_cyanide": "S(=O)(=O)C#N",
    "Sulphate_Ester": "COS(=O)O[C,c]",
    "sulphonates": "COS(=O)(=O)[C,c]",
    "Sulphur_Nitrogen_single_bond": "[SX2H0]!@[N]",
    "Tetraazinane": "C1NNC=NN1",
    "Thiocyanate": "SC#N",
    "thioesters": "C[O,S;R0][C;R0](=S)",
    "thioles_not_aromatic": "[!a][SX2;H1]",
    "Thiophosphothionate": "P(=S)(-[S;H1,H0$(S(P)C)])(-[O;H1,H0$(O(P)C)])(-N(C)C)",
    "thiourea": "[N;!r][C;!r](=S)[N;!r]",
    "Three_Membered_Heterocycle": "*1[O,S]*1",
    "Tri_Pentavalent_S": "[#16v3,#16v5]",
    "Triacyloxime": "C(=O)N(C(=O))OC(=O)",
    "Triazole": "c1cnnn1!@C!@[NH1][#6]",
    "triflate": "OS(=O)(=O)(C(F)(F)(F))",
    "Triphenyl_Boranyl": "B(c1ccccc1)(c2ccccc2)c3ccccc3",
    "triphenylphosphines": "P(c1aaaaa1)(c1aaaaa1)(c1aaaaa1)",
    "Triphenyl_Silyl": "[Si](c1ccccc1)(c2ccccc2)(c3ccccc3)",
    "Vinyl_Halide": "[Cl,Br,I]C=[!O!R]",
    "Vinyl_Sulphone": "[#6][CH1]!@=[CH1][S;H1,H0$(S(C)C)](=O)(=O)",
    "sulphates": "[#6]S(=O)(=O)O",
    "tropone": "C1C(=O)C=CC=CC=1",
    "Oxime": "[#6]C(=!@N[$(OC),$([OH])])[#6]",
    "hydrazone": "[#6]C(=!@NNa)[#6]",
    "Nitrosone_not_nitro": "[$(N(~!@[#6])!@O);!$([N+]([O-])=O)]",
    "Thiocarbonyl_group": "C=S",
    "acid_anhydrides_2": "[#6]C(=O)!@OC(=!@[N,O])[#6]",
    "trifluroacetate_amide": "FC(F)(F)C(=O)N",
    "triple_bond": "[#6]C#[CH]",
    "Allene_C3": "C=C=C",
    "thiatetrazolidine": "[$(Sc1nnn[nH,n-]1),$(Sc1nn[nH,n-]n1)]",
    "oxy-amide": "[#6]C(=O)!@C!@C(=O)N",
    "formate_formide": "O=[CH][O,N][#6]",
    "pyranone": "O=C1C=COC=C1",
    "Coumarin": "c1cc2C=CC(=O)Oc2cc1",
    "aminothiazole": "s1ccnc1[N!H0]",
    "Thiazolidinone": "O=C1CSCN1",
    "Thiomorpholinedione": "N1C(=O)CSCC1=O",
    "oxepine": "O1C=CC=CC=C1",
    "cyclobutene": "C1CC=C1",
    "poly_sub_atomatic": "*!@c1c(!@*)c(!@*)c(!@*)c(!@*)c1",
    "Isotopes": "[2H,3H,11C,11c,14C,14c,125I,32P,33P,35S]",
    "Undesirable_Elements_Salts": "[Ac,Ag,Am,Ar,As,At,Au,Ba,Be,Bi,Bk,Cd,Ce,Cf,Cm,Cr,Cs,Dy,Er,Eu,Fr,Ga,Gd,Ge,He,Hf,Ho,In,Ir,Kr,La,Lu,Mo,Nb,Nd,Ne,Ni,Np,Os,Pa,Pb,Pd,Pm,Po,Pr,Pt,Pu,Ra,Rb,Re,Rh,Rn,Ru,Sb,Sc,Se,Sm,Sr,Ta,Tb,Tc,Te,Th,Ti,Tl,Tm,U,V,W,Xe,Y,Yb,Zr]",
    "Metal_Carbon_bond": "[#6;$([#6]~[#3,#11,#12,#13,#19,#20,#26,#27,#28,#29,#30])]",
    "Aromatic_N-Oxide_gte_2": "[n+][O-X1].[n+][O-X1]",
    "Nitro_gte_2": "[N+](=O)[O-].[N+](=O)[O-]",
    "Cyano_gte_2": "[C]-[CH0]#[NH0].[C]-[CH0]#[NH0].[C]-[CH0]#[NH0]",
    "Chlor_or_Fluor_gte_5": "[Br,Cl,F].[Br,Cl,F].[Br,Cl,F].[Br,Cl,F].[Br,Cl,F].[Br,Cl,F]",
    "Phosphorus_gte_2": "P.P",
    "Quat_Nitrogen_gte_2": "[N,n;H0;+;!$(N~O);!$(n~O)].[N,n;H0;+;!$(N~O);!$(n~O)].[N,n;H0;+;!$(N~O);!$(n~O)]",
    "Sulfonic_Acid_gte_2": "[C,c]S(=O)(=O)[O;D1].[C,c]S(=O)(=O)[O;D1].[C,c]S(=O)(=O)[O;D1]"
}


def smarts_alerts(mol) -> dict:
    """
    Evaluate SMARTS-based structural alerts.
    Returns a dictionary of triggered alerts.
    
    """
    alerts = {}

    from rdkit import Chem
    for name, smarts in SMARTS_ALERTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            alerts[name] = np.nan
            continue

        alerts[name] = int(mol.HasSubstructMatch(patt))
    
    alerts = {k: v for k, v in alerts.items() if v == 1} # only return triggered alerts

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


def covalent_warhead_alerts(mol) -> dict:
    """
    Detect covalent/reactive functional groups using SMARTS.
    Returns triggered alerts only.
    """
    alerts = {}

    from rdkit import Chem
    for name, smarts in COVALENT_WARHEAD_SMARTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            alerts[name] = np.nan
            continue

        alerts[name] = int(mol.HasSubstructMatch(patt))
    
    alerts = {k: v for k, v in alerts.items() if v == 1} # only return triggered alerts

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


def structural_core_alerts(mol) -> dict:
    """
    Detect common structural cores / scaffolds using SMARTS.
    Returns binary flags (0/1).
    """
    alerts = {}

    from rdkit import Chem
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
    from rdkit import Chem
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


# ============================================================
# Additional drug-likeness filters
# ============================================================


def egan_violations(mol: "Chem.Mol") -> int:
    """
    Check Egan filter violations for oral bioavailability.

    Rules (Egan et al., J. Med. Chem. 2000):
        - TPSA <= 131.6 Å²
        - LogP (Wildman-Crippen) <= 5.88

    Returns 1 if any rule is violated, else 0.

    Example:
        v = egan_violations(mol)
    """
    from rdkit.Chem import MolSurf, Crippen

    tpsa = MolSurf.TPSA(mol)
    logp = Crippen.MolLogP(mol)
    return int(tpsa > 131.6 or logp > 5.88)


def ghose_violations(mol: "Chem.Mol") -> int:
    """
    Count Ghose filter violations for drug-likeness.

    Rules (Ghose et al., J. Comb. Chem. 1999):
        - LogP in [-0.4, 5.6]
        - Molecular weight in [160, 480]
        - Molar refractivity in [40, 130]
        - Number of heavy atoms in [20, 70]

    Returns the number of rules violated (0-4).

    Example:
        v = ghose_violations(mol)
    """
    from rdkit.Chem import Descriptors, Lipinski, Crippen

    logp = Crippen.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    mr = Crippen.MolMR(mol)
    n_atoms = Lipinski.HeavyAtomCount(mol)

    violations = 0
    if not (-0.4 <= logp <= 5.6):
        violations += 1
    if not (160 <= mw <= 480):
        violations += 1
    if not (40 <= mr <= 130):
        violations += 1
    if not (20 <= n_atoms <= 70):
        violations += 1
    return violations


def drug_likeness_summary(mol: "Chem.Mol") -> Dict[str, Any]:
    """
    Compute a unified drug-likeness summary combining multiple rule sets.

    Evaluates Lipinski, Veber, Egan, and Ghose rules for a single molecule.
    A molecule passes the overall check if it has at most one Lipinski violation
    and satisfies at least two of the three remaining filters (Veber, Egan, Ghose).

    Parameters:
        mol: RDKit Mol object.

    Returns:
        Dictionary with keys LipinskiViolations, VeberViolation, EganViolation,
        GhoseViolations, and overall_pass (bool).

    Example:
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        summary = drug_likeness_summary(mol)
        if summary["overall_pass"]:
            print("Drug-like molecule")
    """
    lipinski_v = lipinski_violations(mol)
    veber_v = veber_violation(mol)
    egan_v = egan_violations(mol)
    ghose_v = ghose_violations(mol)

    secondary_passes = int(veber_v == 0) + int(egan_v == 0) + int(ghose_v == 0)
    lipinski_ok = not np.isnan(lipinski_v) and lipinski_v <= 1
    overall_pass = lipinski_ok and secondary_passes >= 2

    return {
        "LipinskiViolations": lipinski_v,
        "VeberViolation": veber_v,
        "EganViolation": egan_v,
        "GhoseViolations": ghose_v,
        "overall_pass": bool(overall_pass),
    }


def calculate_alerts_dataframe(
    df: "pd.DataFrame",
    smiles_col: str = "SMILES",
) -> "pd.DataFrame":
    """
    Apply structural alert functions to each molecule in a DataFrame.

    For each valid SMILES, computes Lipinski violations, Veber violation,
    charge alerts, size alerts, and the total count of triggered SMARTS alerts.
    Invalid SMILES receive NaN for all alert columns.

    Parameters:
        df: DataFrame containing a SMILES column.
        smiles_col: Name of the column with SMILES strings.

    Returns:
        DataFrame indexed like the input with columns:
        LipinskiViolations, VeberViolation, FormalChargeTotal,
        HasQuaternaryAmmonium, HasMultipleCharges, TooHeavy_MW600,
        TooManyHeavyAtoms_60, NumSmartsAlerts.

    Example:
        df_alerts = calculate_alerts_dataframe(df, smiles_col="SMILES_clean")
        df_alerts["LipinskiViolations"].value_counts()
    """
    import pandas as pd
    from rdkit import Chem

    nan_row = {
        "LipinskiViolations": np.nan,
        "VeberViolation": np.nan,
        "FormalChargeTotal": np.nan,
        "HasQuaternaryAmmonium": np.nan,
        "HasMultipleCharges": np.nan,
        "TooHeavy_MW600": np.nan,
        "TooManyHeavyAtoms_60": np.nan,
        "NumSmartsAlerts": np.nan,
    }

    rows = []
    for smi in df[smiles_col]:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            rows.append(nan_row.copy())
            continue

        charge = charge_alerts(mol)
        size = size_alerts(mol)
        n_smarts = len(smarts_alerts(mol))

        rows.append({
            "LipinskiViolations": lipinski_violations(mol),
            "VeberViolation": veber_violation(mol),
            "FormalChargeTotal": charge["FormalChargeTotal"],
            "HasQuaternaryAmmonium": charge["HasQuaternaryAmmonium"],
            "HasMultipleCharges": charge["HasMultipleCharges"],
            "TooHeavy_MW600": size["TooHeavy_MW600"],
            "TooManyHeavyAtoms_60": size["TooManyHeavyAtoms_60"],
            "NumSmartsAlerts": n_smarts,
        })

    return pd.DataFrame(rows, index=df.index)

# def smarts_df(df, smiles_col: str) -> Dict[int, dict]:
#     """
#     Calculate SMARTS-based alerts for a dataframe column of SMILES strings.
# 
#     adds the triggered smarts columns to the dataframe
# 
#     Args:
#         df: DataFrame containing SMILES strings.
#         smiles_col: Name of the column with SMILES strings.
# 
#     Returns:
#         Dictionary mapping DataFrame index to triggered SMARTS alerts.
# 
#     """
#     import pandas as pd
# 
#     from rdkit import Chem
# 
#     results = {}
#     for idx, row in df.iterrows():
#         smiles = row[smiles_col]
#         alerts = calculate_alerts(smiles)
#         results[idx] = alerts
# 
#     # Create DataFrame from results
#     alerts_df = pd.DataFrame.from_dict(results, orient='index').fillna(0).astype(int)
# 
#     # Merge with original DataFrame
#     df.reset_index(drop=True, inplace=True)
#     alerts_df.reset_index(drop=True, inplace=True)
#     df_alerts = pd.concat([df, alerts_df], axis=1)
# 
#     return df_alerts


# def chemical_garbage(smiles: str) -> bool:
#     """
#     Detecta PAINS y otras estructuras problemáticas (basura química).
#     
#     Returns:
#         True si es basura (debe filtrarse), False si es aceptable.
#     """
# 
#     from rdkit import Chem
#     from rdkit.Chem import FilterCatalog
# 
#     mol = Chem.MolFromSmiles(smiles)
#     if not mol:
#         return True # SMILES inválido es basura por definición
# 
#     # Cargar catálogo de PAINS (incluye A, B y C)
#     params = FilterCatalog.FilterCatalogParams()
#     params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCategory.PAINS)
#     catalog = FilterCatalog.FilterCatalog(params)
# 
#     # 1. Chequeo de PAINS
#     if catalog.HasMatch(mol):
#         return True
# 
#     # 2. Filtro manual de grupos altamente reactivos o inestables
#     # Haluros de ácido, aldehídos (reactivos), peróxidos, grupos nitroso
#     unwanted_smarts = [
#         '[C;H1,H2]=O',           # Aldehídos
#         'C(=O)[Cl,Br,I]',        # Haluros de ácido
#         'O-O',                   # Peróxidos
#         '[N;!R]-[N;!R]=O',       # Nitrosos
#         '[S&D2,S&D3,S&D4]-S',    # Disulfuros y polisulfuros
#         '[P,S,Cl,Br,I]-[P,S,Cl,Br,I]' # Enlaces heteroátomo-heteroátomo lábiles
#     ]
#     
#     for smarts in unwanted_smarts:
#         pattern = Chem.MolFromSmarts(smarts)
#         if mol.HasSubstructMatch(pattern):
#             return True
# 
#     return False
