from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from apps import ui_helpers as uh

st.set_page_config(page_title="PharmaToxAI Streamlit", layout="wide")


def _init_state() -> None:
    defaults = {
        "raw_df": None,
        "smiles_col": None,
        "target_col": None,
        "valid_df": None,
        "invalid_df": None,
        "features_df": None,
        "pred_df": None,
        "metrics": None,
        "model": None,
        "model_path": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


@st.cache_data
def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


@st.cache_data
def _compute_features(smiles: tuple[str, ...], strategy: str) -> pd.DataFrame:
    return uh.compute_features(list(smiles), strategy)


@st.cache_resource
def _load_model(path: str):
    return uh.load_model_any(Path(path))


def main() -> None:
    _init_state()
    st.title("PharmaToxAI — QSAR/QSPR Web UI")

    tabs = st.tabs(["Home", "Data", "Descriptors", "Prediction", "Evaluation", "Interpretability", "Reports"])

    with tabs[0]:
        st.subheader("Capacidades detectadas")
        st.write({
            "data_dir": str(uh.DATA_DIR),
            "model_dir": str(uh.MODEL_DIR),
            "output_dir": str(uh.OUTPUT_DIR),
            "report_dir": str(uh.REPORT_DIR),
        })
        models = uh.list_models()
        st.write(f"Modelos detectados: {len(models)}")
        if not models:
            st.warning("No se encontraron modelos entrenados en el directorio configurado.")

    with tabs[1]:
        st.subheader("Ingreso de moléculas")
        txt = st.text_area("SMILES (uno por línea)")
        up = st.file_uploader("CSV", type=["csv"])
        manual_smiles = [x.strip() for x in txt.splitlines() if x.strip()]
        if up is not None:
            df = _read_csv_bytes(up.getvalue())
            st.session_state.raw_df = df
            cols = uh.detect_smiles_columns(df) or list(df.columns)
            st.session_state.smiles_col = st.selectbox("Columna SMILES", cols)
            target_opts = [None] + [c for c in df.columns if c != st.session_state.smiles_col]
            st.session_state.target_col = st.selectbox("Columna target (opcional)", target_opts)
            smiles_from_df = df[st.session_state.smiles_col].astype(str).tolist()
            valid_df, invalid_df = uh.validate_smiles_list(smiles_from_df)
        else:
            valid_df, invalid_df = uh.validate_smiles_list(manual_smiles)
            st.session_state.raw_df = pd.DataFrame({"smiles": manual_smiles}) if manual_smiles else None
            st.session_state.smiles_col = "smiles"
        st.session_state.valid_df = valid_df
        st.session_state.invalid_df = invalid_df
        c1, c2 = st.columns(2)
        c1.write("Válidas")
        c1.dataframe(valid_df)
        c2.write("Inválidas")
        c2.dataframe(invalid_df)

    with tabs[2]:
        st.subheader("Cálculo de features")
        strategy = st.selectbox("Estrategia", ["RDKit descriptors", "Morgan fingerprints", "MACCS fingerprints"])
        if st.button("Calcular features"):
            if st.session_state.valid_df is None or st.session_state.valid_df.empty:
                st.warning("No hay moléculas válidas.")
            else:
                feats = _compute_features(tuple(st.session_state.valid_df["smiles"].tolist()), strategy)
                st.session_state.features_df = feats
        if st.session_state.features_df is not None:
            st.dataframe(st.session_state.features_df.head(50))
            st.download_button("Descargar features CSV", st.session_state.features_df.to_csv(index=False), "features.csv")

    with tabs[3]:
        st.subheader("Predicción")
        models = uh.list_models()
        if not models:
            st.warning("No hay modelos disponibles.")
        else:
            selected = st.selectbox("Modelo", [str(m) for m in models])
            if st.button("Cargar modelo"):
                st.session_state.model = _load_model(selected)
                st.session_state.model_path = selected
            if st.button("Predecir"):
                if st.session_state.model is None:
                    st.warning("Cargá un modelo primero.")
                elif st.session_state.features_df is None:
                    st.warning("Calculá features antes de predecir.")
                else:
                    try:
                        y_pred = uh.predict_with_model(st.session_state.model, st.session_state.features_df)
                        st.session_state.pred_df = pd.DataFrame({"prediction": y_pred})
                    except Exception as e:
                        st.exception(e)
        if st.session_state.pred_df is not None:
            st.dataframe(st.session_state.pred_df)
            st.download_button("Descargar predicciones CSV", st.session_state.pred_df.to_csv(index=False), "predictions.csv")

    with tabs[4]:
        st.subheader("Evaluación")
        if st.session_state.pred_df is None:
            st.info("Generá predicciones para evaluar.")
        else:
            y_true = None
            if st.session_state.raw_df is not None and st.session_state.target_col:
                y_true = st.session_state.raw_df[st.session_state.target_col].reset_index(drop=True)
            if y_true is None:
                st.warning("No hay columna target cargada.")
            else:
                n = min(len(y_true), len(st.session_state.pred_df))
                metrics = uh.evaluate_predictions(y_true.iloc[:n], st.session_state.pred_df["prediction"].iloc[:n].to_numpy())
                st.session_state.metrics = metrics
                st.json(metrics)

    with tabs[5]:
        st.subheader("Interpretabilidad")
        st.info("Sección base habilitada. Si el modelo soporta SHAP/importancias, integrarlo con funciones de pharmatoxai.evaluation.")

    with tabs[6]:
        st.subheader("Export")
        if st.session_state.valid_df is not None:
            st.download_button("Descargar smiles válidos", st.session_state.valid_df.to_csv(index=False), "validated_smiles.csv")
        if st.session_state.metrics is not None:
            st.download_button("Descargar métricas JSON", pd.Series(st.session_state.metrics).to_json(), "metrics.json")


if __name__ == "__main__":
    main()
