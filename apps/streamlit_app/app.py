from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


st.set_page_config(
    page_title="PharmaToxAI Inference",
    layout="wide",
)

st.title("PharmaToxAI Inference")

st.write(
    "Local QSAR inference frontend. Select a saved model, enter SMILES or upload "
    "a table, then run the existing PharmaToxAI inference and AD routines."
)

st.info(
    "This app is isolated under apps/streamlit_app and only imports the package "
    "from src/pharmatoxai. It does not train models or modify project artifacts."
)

st.subheader("Available Pages")
st.page_link("pages/molecular_editor.py", label="Molecular Editor")
st.page_link("pages/single_prediction.py", label="Single Prediction")
st.page_link("pages/batch_prediction.py", label="Batch Prediction")
st.page_link("pages/model_inspection.py", label="Model Inspection")

st.subheader("Expected Saved Model Format")
st.write(
    "Use a directory produced by `pharmatoxai.model_persistence.save_model`, "
    "containing at least `metadata.json` and `model.pkl`. Applicability-domain "
    "results require saved training features such as `X_train.csv`."
)
