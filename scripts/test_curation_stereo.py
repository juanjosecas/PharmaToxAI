import sys
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pharmatoxai.curation import PharmaToxCurator, _smiles_to_identity


def test_keep_stereo_false_preserves_double_bond_ez():
    curator = PharmaToxCurator(keep_stereo=False, tautomers=False)

    normalized_e = curator.curate("C/C=C/C")
    normalized_z = curator.curate("C/C=C\\C")

    assert normalized_e != normalized_z


def test_keep_stereo_false_removes_tetrahedral_chirality_only():
    curator = PharmaToxCurator(keep_stereo=False, tautomers=False)

    normalized_r = curator.curate("C[C@H](F)/C=C/C")
    normalized_s = curator.curate("C[C@@H](F)/C=C/C")

    assert normalized_r == normalized_s


def test_identity_preserves_ez_and_collapses_rs():
    assert _smiles_to_identity("C/C=C/C") != _smiles_to_identity("C/C=C\\C")
    assert _smiles_to_identity("C[C@H](F)/C=C/C") == _smiles_to_identity(
        "C[C@@H](F)/C=C/C"
    )
