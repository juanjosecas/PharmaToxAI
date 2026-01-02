# Validation Report

This report reflects the updated QSAR workflow module layout.

## Module Coverage

| Module | Status | Purpose |
| --- | --- | --- |
| `data_io.py` | ✅ Valid | Multi-format data loading |
| `curation.py` | ✅ Valid | SMILES curation with PharmaToxCurator class |
| `featurization.py` | ✅ Valid | Descriptors and fingerprints |
| `feature_cleaning.py` | ✅ Valid | Descriptor preprocessing and cleaning |
| `alerts.py` | ✅ Valid | Chemical alerts and structural flags |
| `splitting.py` | ✅ Valid | Train-test splitting strategies |
| `training.py` | ✅ Valid | Model training and GridSearch |
| `evaluation.py` | ✅ Valid | Metrics and applicability domain |
| `eda.py` | ✅ Valid | EDA, plots, scaffolds |

## Import Checks (Updated)

✅ `from pharmatoxai.data_io import load_data`

✅ `from pharmatoxai.curation import stdsmi`

✅ `from pharmatoxai.featurization import generate_fingerprints_dataframe`

✅ `from pharmatoxai.featurization import calculate_descriptors_dataframe`

✅ `from pharmatoxai.feature_cleaning import clean_descriptors`

✅ `from pharmatoxai.eda import smiles_to_mols`

## Notes

- Legacy wrapper modules were removed to keep a single, consistent API surface.
- Update downstream imports to the consolidated module names.
