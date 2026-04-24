from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import Draw


def mol_from_smiles(smiles: str):
    if not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def find_nitrosamine_pattern(mol):
    if mol is None:
        return []

    pattern = Chem.MolFromSmarts("N(N=O)")
    matches = mol.GetSubstructMatches(pattern)
    results = []

    for match in matches:
        n_index = match[0]
        nitroso_n = match[1]
        alpha_carbons = []

        n_atom = mol.GetAtomWithIdx(n_index)
        for neighbor in n_atom.GetNeighbors():
            if neighbor.GetIdx() == nitroso_n:
                continue
            if neighbor.GetAtomicNum() == 6:
                alpha_carbons.append(neighbor.GetIdx())

        results.append({"n_index": n_index, "alpha_carbons": sorted(alpha_carbons)})

    return results


def _match_atoms(mol, smarts: str) -> list[set[int]]:
    patt = Chem.MolFromSmarts(smarts)
    return [set(match) for match in mol.GetSubstructMatches(patt)] if patt is not None else []


def _ewg_on_alpha_or_neighbors(mol, alpha_set: set[int]) -> bool:
    search_zone = set(alpha_set)
    for idx in alpha_set:
        atom = mol.GetAtomWithIdx(idx)
        search_zone.update(nei.GetIdx() for nei in atom.GetNeighbors())

    ewg_patterns = ["C#N", "C=O", "C(F)(F)F"]
    for smarts in ewg_patterns:
        for atoms in _match_atoms(mol, smarts):
            if atoms & search_zone:
                return True
    return False


def _has_beta_oh(mol, n_index: int, alpha_set: set[int]) -> bool:
    beta_atoms = set()
    for alpha_idx in alpha_set:
        alpha_atom = mol.GetAtomWithIdx(alpha_idx)
        for nei in alpha_atom.GetNeighbors():
            nei_idx = nei.GetIdx()
            if nei_idx == n_index or nei_idx in alpha_set:
                continue
            if nei.GetAtomicNum() == 6:
                beta_atoms.add(nei_idx)

    for beta_idx in beta_atoms:
        beta_atom = mol.GetAtomWithIdx(beta_idx)
        for nei in beta_atom.GetNeighbors():
            if nei.GetAtomicNum() == 8 and nei.GetTotalNumHs() > 0:
                return True
    return False


def _ring_size_for_atom(mol, atom_index: int):
    ring_info = mol.GetRingInfo()
    atom_rings = [ring for ring in ring_info.AtomRings() if atom_index in ring]
    if not atom_rings:
        return None
    return min(len(ring) for ring in atom_rings)


def compute_nitrosamine_features(mol, pattern):
    if mol is None:
        return {}

    n_index = pattern.get("n_index")
    alpha_carbons = pattern.get("alpha_carbons", [])
    alpha_set = set(alpha_carbons)

    alpha_h_counts = [mol.GetAtomWithIdx(idx).GetTotalNumHs() for idx in alpha_carbons]
    n_alpha_h_total = int(sum(alpha_h_counts))
    n_alpha_h_max = int(max(alpha_h_counts)) if alpha_h_counts else 0

    has_tertiary_alpha = False
    for idx in alpha_carbons:
        atom = mol.GetAtomWithIdx(idx)
        carbon_neighbors = sum(nei.GetAtomicNum() == 6 for nei in atom.GetNeighbors())
        if carbon_neighbors >= 3:
            has_tertiary_alpha = True
            break

    has_ewg_alpha = _ewg_on_alpha_or_neighbors(mol, alpha_set) if alpha_set else False
    has_beta_oh = _has_beta_oh(mol, n_index, alpha_set) if alpha_set else False

    is_in_ring = bool(mol.GetAtomWithIdx(n_index).IsInRing())
    ring_size = _ring_size_for_atom(mol, n_index) if is_in_ring else None

    return {
        "n_alpha_h_total": n_alpha_h_total,
        "n_alpha_h_max": n_alpha_h_max,
        "has_tertiary_alpha": has_tertiary_alpha,
        "has_ewg_alpha": has_ewg_alpha,
        "has_beta_oh": has_beta_oh,
        "is_in_ring": is_in_ring,
        "ring_size": ring_size,
    }


def compute_nitrosamine_score(features: dict):
    base = int(features.get("n_alpha_h_total", 0))
    if features.get("has_tertiary_alpha"):
        base -= 1
    if features.get("has_ewg_alpha"):
        base += 1
    if features.get("has_beta_oh"):
        base += 1
    if features.get("is_in_ring"):
        base += 1

    return max(0, min(5, base))


def _nitroso_group_atoms(mol, n_index: int):
    n_atom = mol.GetAtomWithIdx(n_index)
    nitroso_n = None
    nitroso_o = None

    for nei in n_atom.GetNeighbors():
        if nei.GetAtomicNum() != 7:
            continue
        for nn in nei.GetNeighbors():
            if nn.GetAtomicNum() == 8:
                bond = mol.GetBondBetweenAtoms(nei.GetIdx(), nn.GetIdx())
                if bond is not None and bond.GetBondType() == Chem.BondType.DOUBLE:
                    nitroso_n = nei.GetIdx()
                    nitroso_o = nn.GetIdx()
                    break
        if nitroso_n is not None:
            break

    return nitroso_n, nitroso_o


def draw_nitrosamine(mol, pattern, size=(300, 300)):
    if mol is None:
        return None

    n_index = pattern.get("n_index")
    nitroso_n, nitroso_o = _nitroso_group_atoms(mol, n_index)

    highlight_atoms = [n_index]
    highlight_colors = {n_index: (0.2, 0.4, 1.0)}

    if nitroso_n is not None:
        highlight_atoms.append(nitroso_n)
        highlight_colors[nitroso_n] = (1.0, 0.2, 0.2)
    if nitroso_o is not None:
        highlight_atoms.append(nitroso_o)
        highlight_colors[nitroso_o] = (1.0, 0.2, 0.2)

    img = Draw.MolToImage(
        mol,
        size=size,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors,
    )
    return img


def analyze_nitrosamine(smiles: str):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return {
            "valid": False,
            "patterns": [],
            "features": [],
            "scores": [],
            "max_score": 0,
        }

    patterns = find_nitrosamine_pattern(mol)
    features = [compute_nitrosamine_features(mol, p) for p in patterns]
    scores = [compute_nitrosamine_score(f) for f in features]

    return {
        "valid": True,
        "patterns": patterns,
        "features": features,
        "scores": scores,
        "max_score": max(scores) if scores else 0,
    }


def analyze_nitrosamine_list(smiles_list: list):
    return [analyze_nitrosamine(smiles) for smiles in smiles_list]
