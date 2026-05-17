# PharmaToxAI Streamlit Inference App

Local optional frontend for QSAR inference.

Run from the repository root:

```bash
streamlit run apps/streamlit_app/app.py
```

If the active environment does not expose `streamlit`, install the project
requirements or the optional frontend list:

```bash
pip install -r apps/streamlit_app/requirements_optional.txt
```

The app expects saved models produced by `pharmatoxai.model_persistence.save_model`.
Use a model directory containing `metadata.json` and `model.pkl`. Applicability
domain output is available when the saved model includes `X_train.csv`.

## Pages

- `Molecular Editor`: draw or edit a molecule in local Ketcher, extract SMILES/Molfile, and run single-molecule inference.
- `Single Prediction`: enter one SMILES and run prediction.
- `Batch Prediction`: upload CSV, Excel, SMI, or TXT input and export predictions.
- `Model Inspection`: inspect saved model metadata, features, metrics, and AD artifacts.

## Ketcher

Ketcher is embedded locally under `assets/ketcher` using the official
`ketcher-standalone-3.12.0.zip` release bundle from EPAM Ketcher. The Streamlit
component wraps the local `standalone/index.html` in a same-origin iframe and
uses the documented Promise-based Ketcher API methods `getSmiles()`,
`getMolfile()`, `setMolecule()`, and `ketcher.editor.subscribe("change", ...)`.
This keeps structure conversion local and avoids the remote `/v2` Indigo
service used by the non-standalone bundle.

## Decoupling

This folder is an external client layer. It imports from `src/pharmatoxai` and
keeps Streamlit-specific code under `apps/streamlit_app`. Deleting this folder
does not remove or alter package code, notebooks, scripts, models, or training
pipelines.
