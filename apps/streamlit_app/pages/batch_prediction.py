from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.file_parsing import dataframe_to_csv_bytes, parse_uploaded_table
from utils.inference_helpers import available_models, find_smiles_column, run_inference


st.set_page_config(page_title="Batch Prediction", layout="wide")
st.title("Batch Prediction")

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

uploaded_file = st.file_uploader("Input file", type=["csv", "xlsx", "xls", "smi", "txt"])

if uploaded_file is None:
    st.stop()

try:
    input_df = parse_uploaded_table(uploaded_file)
    if input_df.empty:
        st.warning("The uploaded file did not contain any rows.")
        st.stop()

    st.subheader("Input Preview")
    st.dataframe(input_df.head(20), use_container_width=True)

    try:
        default_smiles_col = find_smiles_column(input_df)
    except ValueError:
        default_smiles_col = input_df.columns[0]
    smiles_col = st.selectbox(
        "SMILES column",
        input_df.columns.tolist(),
        index=input_df.columns.tolist().index(default_smiles_col),
    )

    if st.button("Run batch prediction", type="primary"):
        result = run_inference(
            model_path=model_path,
            input_df=input_df,
            smiles_col=smiles_col,
            curate_smiles=curate_smiles,
            feature_backend=feature_backend,
            calculate_ad=calculate_ad,
        )
        results_df = result["results_df"]

        st.subheader("Results")
        st.dataframe(results_df, use_container_width=True)

        metric_cols = st.columns(4)
        metric_cols[0].metric("Rows", len(results_df))
        metric_cols[1].metric("Mean prediction", f"{pd.to_numeric(results_df['prediction']).mean():.4g}")
        metric_cols[2].metric("Min prediction", f"{pd.to_numeric(results_df['prediction']).min():.4g}")
        metric_cols[3].metric("Max prediction", f"{pd.to_numeric(results_df['prediction']).max():.4g}")

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(pd.to_numeric(results_df["prediction"], errors="coerce").dropna(), bins=30, color="#4c78a8")
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Count")
        ax.set_title("Prediction distribution")
        st.pyplot(fig)

        if "In_AD" in results_df.columns:
            ad_counts = results_df["In_AD"].value_counts(dropna=False).rename_axis("In_AD").reset_index(name="count")
            st.subheader("Applicability Domain")
            st.dataframe(ad_counts, use_container_width=True)

            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(ad_counts["In_AD"].astype(str), ad_counts["count"], color=["#4c78a8", "#e45756"][: len(ad_counts)])
            ax.set_xlabel("Inside AD")
            ax.set_ylabel("Count")
            st.pyplot(fig)

        if result["feature_diagnostics"]["errors"]:
            with st.expander("Feature diagnostics"):
                for message in result["feature_diagnostics"]["errors"]:
                    st.warning(message)

        st.download_button(
            "Download CSV",
            data=dataframe_to_csv_bytes(results_df),
            file_name="pharmatoxai_predictions.csv",
            mime="text/csv",
        )

except Exception as exc:
    st.error(str(exc))
