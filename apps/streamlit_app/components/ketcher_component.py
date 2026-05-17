from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components


KETCHER_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "ketcher"

_ketcher_editor = components.declare_component(
    "ketcher_editor",
    path=str(KETCHER_ASSET_DIR),
)


def ketcher_editor(
    initial_molecule: str = "",
    height: int = 620,
    key: str | None = None,
) -> dict:
    value = _ketcher_editor(
        initial_molecule=initial_molecule,
        height=height,
        default={"smiles": "", "molfile": "", "error": "", "revision": 0},
        key=key,
    )
    return value or {"smiles": "", "molfile": "", "error": "", "revision": 0}
