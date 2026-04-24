# QM Featurization Module

## Overview

The `qm_featurization` module generates interpretable electronic features with
xTB. It is separate from `featurization.py` because these calculations require
3D conformer generation, external command execution, and per-molecule working
directories.

## Main Functions

### `load_smiles_input_dataframe()`

Load `.csv`, `.xlsx`, `.txt`, or `.smi` inputs and normalize the SMILES column
to `SMILES`.

```python
from pharmatoxai.qm_featurization import load_smiles_input_dataframe

df_input = load_smiles_input_dataframe("molecules.csv", smiles_col="SMILES")
```

### `calculate_xtb_features()`

Calculate xTB features for one SMILES string.

```python
from pharmatoxai.qm_featurization import calculate_xtb_features

features = calculate_xtb_features(
    "CCO",
    work_root="xtb_runs",
    charge=0,
    uhf=0,
    gfn_level=2,
    do_opt=False,
    wbo=True,
    esp=False,
    fukui=False,
)
```

The returned dictionary includes global electronic descriptors such as HOMO,
LUMO, gap, dipole, partial-charge summaries, and derived conceptual DFT
features such as hardness, softness, electronegativity, and electrophilicity.

### `calculate_xtb_features_dataframe()`

Calculate xTB features for a dataframe.

```python
from pharmatoxai.qm_featurization import calculate_xtb_features_dataframe

df_qm = calculate_xtb_features_dataframe(
    df,
    smiles_col="SMILES_clean",
    work_root="xtb_runs",
    charge_col="charge",
    uhf_col="uhf",
    solvent_col="solvent",
    keep_failed=True,
    save_every=25,
    partial_output="xtb_results_partial.csv",
)
```

By default, failed molecules are dropped, matching the behavior of the existing
feature generators. Set `keep_failed=True` to preserve failed rows with
`xtb_status` and `xtb_error`.

## Local Property Helpers

The module also exposes small functions for inspecting xTB local outputs:

- `build_atom_dataframe()`
- `parse_wbo_file()`
- `parse_esp_points()`
- `parse_esp_profile()`
- `parse_fukui_stdout()`
- `summarize_wbo()`
- `summarize_esp()`
- `summarize_fukui()`
- `atom_dataframe_from_result_row()`
- `export_rich_feature_tables()`
- `draw_atom_property_map()`

These helpers make the scalar features traceable back to atom-level and
bond-level xTB outputs.
