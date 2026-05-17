from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pharmatoxai.visualization import molecule_to_image


def render_smiles_image(smiles: str, size: tuple[int, int] = (320, 240)):
    return molecule_to_image(
        smiles,
        size=size,
        color_scheme="cpk",
        transparent_background=False,
    )


def valid_smiles(smiles: str) -> bool:
    try:
        from rdkit import Chem

        return Chem.MolFromSmiles(smiles) is not None
    except Exception:
        return False
