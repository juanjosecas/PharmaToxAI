from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

from pharmatoxai.curation import standard_smiles
from pharmatoxai.evaluation import applicability_domain
from pharmatoxai.featurization import calculate_descriptors_dataframe, generate_fingerprints_dataframe
from pharmatoxai.inference import predict, validate_features
from pharmatoxai.model_persistence import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "notebooks" / "models" / "qsar_regression_lgbm"


def _read_metadata(model_path: Path) -> dict[str, Any]:
    with open(model_path / "metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _feature_names(metadata: dict[str, Any]) -> list[str]:
    return metadata.get("feature_names") or metadata.get("features_RFE") or []


def _prepare_input_df(smiles: list[str], smiles_col: str = "SMILES") -> pd.DataFrame:
    df = pd.DataFrame({smiles_col: smiles})
    return standard_smiles(df, smiles_col=smiles_col, n_jobs=1, remove_invalid=True)


def _build_features(df_clean: pd.DataFrame, model_smiles_col: str, feature_names: list[str]) -> pd.DataFrame:
    requested = set(feature_names)
    feature_df = df_clean.copy()

    non_fp = [c for c in feature_names if not c.startswith(("MorganFP_", "MACCS_"))]
    if non_fp:
        desc_df = calculate_descriptors_dataframe(df_clean[[model_smiles_col]].copy(), smiles_col=model_smiles_col)
        for col in desc_df.columns:
            if col != model_smiles_col and col not in feature_df.columns:
                feature_df[col] = desc_df[col]

    if any(c.startswith("MorganFP_") for c in requested):
        morgan_df = generate_fingerprints_dataframe(
            df_clean[[model_smiles_col]].copy(), smiles_col=model_smiles_col, fp_type="morgan"
        )
        for col in morgan_df.columns:
            if col != model_smiles_col and col not in feature_df.columns:
                feature_df[col] = morgan_df[col]

    if any(c.startswith("MACCS_") for c in requested):
        maccs_df = generate_fingerprints_dataframe(
            df_clean[[model_smiles_col]].copy(), smiles_col=model_smiles_col, fp_type="maccs"
        )
        for col in maccs_df.columns:
            if col != model_smiles_col and col not in feature_df.columns:
                feature_df[col] = maccs_df[col]

    return feature_df


def predict_smiles(smiles: list[str], model_path: Path | None = None) -> dict[str, Any]:
    model_path = model_path or DEFAULT_MODEL_PATH
    metadata = _read_metadata(model_path)
    feature_names = _feature_names(metadata)
    task_type = metadata.get("task_type", metadata.get("task", "unknown"))

    df_clean = _prepare_input_df(smiles)
    model_smiles_col = "SMILES_clean"
    feature_df = _build_features(df_clean, model_smiles_col, feature_names)

    validation = validate_features(str(model_path), feature_df, raise_error=False)
    if validation["missing_features"]:
        raise ValueError(f"Missing required features: {validation['missing_features'][:20]}")

    X_new = feature_df[feature_names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_new = X_new.fillna(X_new.median()).fillna(0)

    return_proba = task_type == "classification"
    pred_output = predict(str(model_path), X_new, return_proba=return_proba, verbose=False)

    if return_proba:
        y_pred, y_proba = pred_output
    else:
        y_pred, y_proba = pred_output, None

    results_df = df_clean.reset_index(drop=True).copy()
    results_df["prediction"] = y_pred

    if y_proba is not None:
        p = np.asarray(y_proba)
        if p.ndim == 2:
            for i in range(p.shape[1]):
                results_df[f"probability_class_{i}"] = p[:, i]
            results_df["probability_max"] = p.max(axis=1)

    loaded = load_model(str(model_path), load_data=True, load_scaler=False, load_ad_info=True, verbose=False)
    X_train = loaded.get("X_train")
    if X_train is not None:
        ad_flags, _, _ = applicability_domain(
            X_train.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce"),
            X_new.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce"),
            alpha=0.975,
            k=5,
            n_components=0.95,
            verbose=False,
        )
        ad_flags = ad_flags.reset_index(drop=True)
        ad_flags["AD_violations"] = ad_flags[["T2_flag", "MD2_flag", "kNN_flag"]].sum(axis=1)
        ad_flags["In_AD"] = ad_flags["AD_violations"] < 2
        results_df = pd.concat([results_df.reset_index(drop=True), ad_flags], axis=1)

    return {
        "task_type": task_type,
        "model_path": str(model_path),
        "rows": results_df.to_dict(orient="records"),
    }


def descriptors_from_smiles(smiles: list[str]) -> list[dict[str, Any]]:
    df = pd.DataFrame({"SMILES": smiles})
    out = calculate_descriptors_dataframe(df, smiles_col="SMILES")
    return out.to_dict(orient="records")


def draw_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    image = Draw.MolToImage(mol, size=(350, 250))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
