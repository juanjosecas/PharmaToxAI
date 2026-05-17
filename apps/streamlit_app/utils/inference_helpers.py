from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pharmatoxai.curation import standard_smiles
from pharmatoxai.evaluation import applicability_domain
from pharmatoxai.featurization import (
    calculate_custom_descriptors_dataframe,
    calculate_descriptors_dataframe,
    calculate_mordred_dataframe,
    generate_fingerprints_dataframe,
)
from pharmatoxai.inference import get_model_info, predict, validate_features
from pharmatoxai.model_persistence import list_saved_models, load_model


SMILES_CANDIDATES = {
    "smiles",
    "smile",
    "canonical_smiles",
    "smiles_clean",
    "standard_smiles",
}


def resolve_path(path_text: str | os.PathLike[str]) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def find_smiles_column(df: pd.DataFrame, preferred: str | None = None) -> str:
    if preferred and preferred in df.columns:
        return preferred

    for column in df.columns:
        if str(column).strip().lower() in SMILES_CANDIDATES:
            return column

    raise ValueError(
        "No SMILES column found. Use a column named SMILES, SMILES_clean, "
        "canonical_smiles, or select the column manually."
    )


def available_models(default_directory: str = "models") -> pd.DataFrame:
    models_dir = resolve_path(default_directory)
    if not models_dir.exists():
        return pd.DataFrame()
    models_df = list_saved_models(str(models_dir))
    if models_df.empty:
        return models_df
    models_df["display_name"] = models_df.apply(
        lambda row: f"{row['model_name']} | {row['task_type']} | {row['model_type']}",
        axis=1,
    )
    return models_df


def load_model_context(model_path: str | os.PathLike[str]) -> dict[str, Any]:
    resolved_model_path = resolve_path(model_path)
    loaded = load_model(
        str(resolved_model_path),
        load_data=True,
        load_scaler=False,
        load_cv_results=False,
        load_ad_info=True,
        load_metrics=True,
        verbose=False,
    )
    metadata = loaded.get("metadata", {})
    feature_names = metadata.get("feature_names") or metadata.get("features_RFE") or []
    if not feature_names:
        raise ValueError("The selected model metadata does not contain feature names.")

    return {
        "model_path": resolved_model_path,
        "loaded": loaded,
        "metadata": metadata,
        "feature_names": list(feature_names),
        "task_type": metadata.get("task_type", metadata.get("task", "unknown")),
        "endpoint": metadata.get("endpoint", metadata.get("target", "prediction")),
        "units": metadata.get("units", ""),
    }


def model_summary(model_path: str | os.PathLike[str]) -> dict[str, Any]:
    return get_model_info(str(resolve_path(model_path)), verbose=False)


def input_dataframe_from_smiles(smiles_text: str) -> pd.DataFrame:
    smiles_values = [
        line.strip().split()[0]
        for line in smiles_text.splitlines()
        if line.strip() and not line.strip().lower().startswith("smiles")
    ]
    return pd.DataFrame({"SMILES": smiles_values})


def clean_smiles_dataframe(
    df: pd.DataFrame,
    smiles_col: str,
    curate_smiles: bool = True,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, str]:
    if curate_smiles:
        cleaned = standard_smiles(
            df.copy(),
            smiles_col=smiles_col,
            n_jobs=n_jobs,
            chunksize=200,
            deduplicate=False,
        )
        return cleaned, "SMILES_clean"

    clean_df = df.copy()
    clean_df = clean_df[clean_df[smiles_col].notna()].reset_index(drop=True)
    return clean_df, smiles_col


def infer_feature_backend(feature_names: list[str], metadata: dict[str, Any]) -> str:
    explicit_backend = metadata.get("feature_generator")
    if explicit_backend:
        return explicit_backend

    feature_set = set(feature_names)
    has_morgan = any(name.startswith("MorganFP_") for name in feature_set)
    has_maccs = any(name.startswith("MACCS_") for name in feature_set)
    has_fingerprints = has_morgan or has_maccs
    has_other_features = any(
        not name.startswith(("MorganFP_", "MACCS_")) for name in feature_set
    )
    if has_fingerprints and has_other_features:
        return "mixed"
    if has_morgan:
        return "morgan"
    if has_maccs:
        return "maccs"
    if any(name.startswith("RDKit_") for name in feature_set):
        return "rdkit2d"
    if any(name.startswith("Mordred_") for name in feature_set):
        return "mordred"
    return "auto"


def prepare_features_for_model(
    df: pd.DataFrame,
    smiles_col: str,
    feature_names: list[str],
    metadata: dict[str, Any],
    feature_backend: str = "auto",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    requested = set(feature_names)
    feature_df = df.copy()
    errors: list[str] = []

    backend_hint = infer_feature_backend(feature_names, metadata)
    backend = backend_hint if feature_backend == "auto" else feature_backend
    prefer_mordred = backend in {"auto", "mordred", "mixed"}
    prefer_rdkit = backend in {"auto", "rdkit", "rdkit2d", "rdkit_full", "mixed"}

    need_morgan = any(column.startswith("MorganFP_") for column in requested)
    need_maccs = any(column.startswith("MACCS_") for column in requested)
    fingerprint_columns = {
        column
        for column in requested
        if column.startswith("MorganFP_") or column.startswith("MACCS_")
    }
    need_descriptor_columns = bool(requested - fingerprint_columns)

    if need_descriptor_columns and prefer_mordred:
        try:
            mordred_df = calculate_mordred_dataframe(
                df[[smiles_col]].copy(),
                smiles_col=smiles_col,
                include_3d=False,
                nproc=1,
            )
            feature_df = _merge_new_columns(feature_df, mordred_df, smiles_col, prefixes=["Mordred_"])
        except Exception as exc:
            errors.append(f"Mordred descriptors were not available: {exc}")

    missing = [column for column in feature_names if column not in feature_df.columns]
    non_fingerprint_missing = [
        column for column in missing if not column.startswith(("MorganFP_", "MACCS_"))
    ]

    if non_fingerprint_missing and prefer_rdkit:
        try:
            rdkit_df = calculate_descriptors_dataframe(
                df[[smiles_col]].copy(),
                smiles_col=smiles_col,
                rdkit_all=False,
            )
            feature_df = _merge_new_columns(feature_df, rdkit_df, smiles_col, prefixes=["RDKit_"])
        except Exception as exc:
            errors.append(f"RDKit curated descriptors failed: {exc}")

    missing = [column for column in feature_names if column not in feature_df.columns]
    non_fingerprint_missing = [
        column for column in missing if not column.startswith(("MorganFP_", "MACCS_"))
    ]

    if non_fingerprint_missing and prefer_rdkit:
        try:
            custom_df = calculate_custom_descriptors_dataframe(
                df[[smiles_col]].copy(),
                smiles_col=smiles_col,
            )
            feature_df = _merge_new_columns(feature_df, custom_df, smiles_col, prefixes=["RDKit_"])
        except Exception as exc:
            errors.append(f"Custom descriptors failed: {exc}")

    missing = [column for column in feature_names if column not in feature_df.columns]
    non_fingerprint_missing = [
        column for column in missing if not column.startswith(("MorganFP_", "MACCS_"))
    ]

    if non_fingerprint_missing and prefer_rdkit:
        try:
            rdkit_all_df = calculate_descriptors_dataframe(
                df[[smiles_col]].copy(),
                smiles_col=smiles_col,
                rdkit_all=True,
            )
            feature_df = _merge_new_columns(feature_df, rdkit_all_df, smiles_col, prefixes=["RDKit_"])
        except Exception as exc:
            errors.append(f"Full RDKit descriptors failed: {exc}")

    if need_morgan:
        morgan_df = generate_fingerprints_dataframe(
            df[[smiles_col]].copy(),
            smiles_col=smiles_col,
            radius=2,
            n_bits=2048,
            fp_type="morgan",
        )
        feature_df = _merge_new_columns(feature_df, morgan_df, smiles_col)

    if need_maccs:
        maccs_df = generate_fingerprints_dataframe(
            df[[smiles_col]].copy(),
            smiles_col=smiles_col,
            fp_type="maccs",
        )
        feature_df = _merge_new_columns(feature_df, maccs_df, smiles_col)

    diagnostics = {
        "backend": backend,
        "backend_hint": backend_hint,
        "errors": errors,
        "missing_features": [column for column in feature_names if column not in feature_df.columns],
    }
    return feature_df, diagnostics


def run_inference(
    model_path: str | os.PathLike[str],
    input_df: pd.DataFrame,
    smiles_col: str,
    curate_smiles: bool = True,
    feature_backend: str = "auto",
    calculate_ad: bool = True,
    ad_alpha: float = 0.975,
    ad_k: int = 5,
    ad_pca_components: float = 0.95,
) -> dict[str, Any]:
    context = load_model_context(model_path)
    cleaned_df, model_smiles_col = clean_smiles_dataframe(
        input_df,
        smiles_col=smiles_col,
        curate_smiles=curate_smiles,
        n_jobs=1,
    )
    if cleaned_df.empty:
        raise ValueError("No valid SMILES remained after cleanup.")

    feature_df, feature_diagnostics = prepare_features_for_model(
        cleaned_df,
        smiles_col=model_smiles_col,
        feature_names=context["feature_names"],
        metadata=context["metadata"],
        feature_backend=feature_backend,
    )

    validation = validate_features(str(context["model_path"]), feature_df, raise_error=False)
    if validation["missing_features"]:
        raise ValueError(
            "Cannot predict because required features are missing: "
            + ", ".join(validation["missing_features"][:20])
        )

    X_new = feature_df[context["feature_names"]].copy()
    X_new = X_new.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    X_train = context["loaded"].get("X_train")
    if X_train is not None:
        train_medians = (
            X_train.reindex(columns=context["feature_names"])
            .apply(pd.to_numeric, errors="coerce")
            .median()
        )
    else:
        train_medians = X_new.median()
    X_new = X_new.fillna(train_medians).fillna(0)

    return_proba = context["task_type"] == "classification"
    prediction_output = predict(
        str(context["model_path"]),
        X_new,
        return_proba=return_proba,
        verbose=False,
    )

    if return_proba:
        predictions, probabilities = prediction_output
    else:
        predictions = prediction_output
        probabilities = None

    results_df = cleaned_df.reset_index(drop=True).copy()
    results_df["prediction"] = predictions
    results_df = attach_probabilities(results_df, probabilities)

    ad_flags = None
    ad_thresholds = None
    ad_artifacts = None
    if calculate_ad and X_train is not None:
        X_train_ad = (
            X_train.reindex(columns=context["feature_names"])
            .apply(pd.to_numeric, errors="coerce")
        )
        X_new_ad = X_new.reindex(columns=context["feature_names"]).apply(
            pd.to_numeric,
            errors="coerce",
        )
        ad_flags, ad_thresholds, ad_artifacts = applicability_domain(
            X_train_ad,
            X_new_ad,
            alpha=ad_alpha,
            k=ad_k,
            n_components=ad_pca_components,
            verbose=False,
        )
        ad_flags = ad_flags.reset_index(drop=True)
        ad_flags["AD_violations"] = ad_flags[["T2_flag", "MD2_flag", "kNN_flag"]].sum(axis=1)
        ad_flags["In_AD"] = ad_flags["AD_violations"] < 2
        results_df = pd.concat([results_df.reset_index(drop=True), ad_flags], axis=1)

    return {
        "context": context,
        "cleaned_df": cleaned_df,
        "feature_df": feature_df,
        "X_new": X_new,
        "results_df": results_df,
        "probabilities": probabilities,
        "ad_flags": ad_flags,
        "ad_thresholds": ad_thresholds,
        "ad_artifacts": ad_artifacts,
        "validation": validation,
        "feature_diagnostics": feature_diagnostics,
        "model_smiles_col": model_smiles_col,
    }


def attach_probabilities(df: pd.DataFrame, probabilities: np.ndarray | None) -> pd.DataFrame:
    if probabilities is None:
        return df

    probability_array = np.asarray(probabilities)
    if probability_array.ndim == 1:
        df["probability"] = probability_array
        return df

    for idx in range(probability_array.shape[1]):
        df[f"probability_class_{idx}"] = probability_array[:, idx]
    df["probability_max"] = probability_array.max(axis=1)
    return df


def _merge_new_columns(
    base_df: pd.DataFrame,
    new_df: pd.DataFrame,
    smiles_col: str,
    prefixes: list[str] | None = None,
) -> pd.DataFrame:
    aligned = new_df.reset_index(drop=True)
    additions = {}
    for column in aligned.columns:
        if column == smiles_col:
            continue
        if column not in base_df.columns:
            additions[column] = aligned[column]
        for prefix in prefixes or []:
            prefixed_column = column if column.startswith(prefix) else f"{prefix}{column}"
            if prefixed_column not in base_df.columns and prefixed_column not in additions:
                additions[prefixed_column] = aligned[column]

    if not additions:
        return base_df
    return pd.concat([base_df.reset_index(drop=True), pd.DataFrame(additions)], axis=1)
