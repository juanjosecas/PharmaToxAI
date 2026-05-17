from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from components.ketcher_component import ketcher_editor
from utils.inference_helpers import available_models, input_dataframe_from_smiles, run_inference
from utils.molecule_rendering import render_smiles_image


st.set_page_config(page_title="Molecular Editor", layout="wide")
st.title("Molecular Editor")

with st.sidebar:
    st.header("Model")
    models_df = available_models("models")
    if not models_df.empty:
        selected_label = st.selectbox("Saved models", models_df["display_name"].tolist())
        model_path = models_df.loc[
            models_df["display_name"] == selected_label,
            "path",
        ].iloc[0]
    else:
        st.caption("No saved models were found under ./models.")
        model_path = st.text_input("Model path", value="models/my_model")

    feature_backend = st.selectbox(
        "Feature backend",
        ["auto", "mordred", "rdkit", "rdkit2d", "rdkit_full", "morgan", "maccs", "mixed"],
        index=0,
    )
    curate_smiles = st.checkbox("Standardize SMILES", value=True)
    calculate_ad = st.checkbox("Calculate applicability domain", value=True)

initial_molecule = st.text_area(
    "Optional molecule to load",
    value="",
    placeholder="SMILES, Molfile, or another Ketcher-supported structure string",
    height=90,
)

editor_value = ketcher_editor(
    initial_molecule=initial_molecule.strip(),
    height=650,
    key="ketcher_molecular_editor",
)

smiles = (editor_value.get("smiles") or "").strip()
molfile = editor_value.get("molfile") or ""
error = editor_value.get("error") or ""

if error:
    st.warning(error)

col_smiles, col_revision = st.columns([4, 1])
col_smiles.text_input("Current SMILES", value=smiles, disabled=True)
col_revision.metric("Editor revision", editor_value.get("revision", 0))

with st.expander("Current Molfile"):
    st.text_area("Molfile", value=molfile, height=220, disabled=True)

left, right = st.columns([1, 2])
with left:
    if smiles:
        image = render_smiles_image(smiles)
        if image is not None:
            st.image(image, caption=smiles)
with right:
    run_button = st.button("Run inference from editor", type="primary", disabled=not smiles)

if run_button:
    try:
        input_df = input_dataframe_from_smiles(smiles)
        result = run_inference(
            model_path=model_path,
            input_df=input_df,
            smiles_col="SMILES",
            curate_smiles=curate_smiles,
            feature_backend=feature_backend,
            calculate_ad=calculate_ad,
        )

        results_df = result["results_df"]
        context = result["context"]

        st.subheader("Prediction")
        metric_cols = st.columns(3)
        metric_cols[0].metric(str(context["endpoint"]), f"{results_df.loc[0, 'prediction']:.5g}")
        if "probability_max" in results_df.columns:
            metric_cols[1].metric("Max probability", f"{results_df.loc[0, 'probability_max']:.3f}")
        if "In_AD" in results_df.columns:
            metric_cols[2].metric("Inside AD", str(bool(results_df.loc[0, "In_AD"])))

        st.dataframe(results_df, use_container_width=True)

        probability_columns = [
            column for column in results_df.columns if column.startswith("probability_class_")
        ]
        if probability_columns:
            probability_df = pd.DataFrame(
                {
                    "class": [column.replace("probability_class_", "") for column in probability_columns],
                    "probability": results_df.loc[0, probability_columns].astype(float).values,
                }
            )
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(probability_df["class"], probability_df["probability"], color="#4c78a8")
            ax.set_xlabel("Class")
            ax.set_ylabel("Probability")
            ax.set_ylim(0, 1)
            st.pyplot(fig)

        if result["feature_diagnostics"]["errors"]:
            with st.expander("Feature diagnostics"):
                for message in result["feature_diagnostics"]["errors"]:
                    st.warning(message)

    except Exception as exc:
        st.error(str(exc))
