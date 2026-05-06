from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pharmatoxai import (
    calculate_descriptors_dataframe,
    evaluate_classification_model,
    evaluate_model,
    generate_fingerprints_dataframe,
    is_valid_smiles,
    list_saved_models,
    load_model,
)

DATA_DIR = Path(os.getenv("PHARMATOXAI_DATA_DIR", "data"))
MODEL_DIR = Path(os.getenv("PHARMATOXAI_MODEL_DIR", "models"))
OUTPUT_DIR = Path(os.getenv("PHARMATOXAI_OUTPUT_DIR", "outputs"))
REPORT_DIR = Path(os.getenv("PHARMATOXAI_REPORT_DIR", "reports"))

SMILES_CANDIDATE_NAMES = ["smiles", "SMILES", "canonical_smiles", "mol", "molecule"]


def detect_smiles_columns(df: pd.DataFrame) -> list[str]:
    lower = {c.lower(): c for c in df.columns}
    detected = [lower[n.lower()] for n in SMILES_CANDIDATE_NAMES if n.lower() in lower]
    if detected:
        return list(dict.fromkeys(detected))
    return [c for c in df.columns if "smile" in c.lower()]


def validate_smiles_list(smiles_list: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for s in smiles_list:
        s = (s or "").strip()
        if not s:
            continue
        ok = is_valid_smiles(s)
        rows.append({"smiles": s, "is_valid": bool(ok)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    return df[df["is_valid"]].copy(), df[~df["is_valid"]].copy()


def compute_features(smiles: list[str], strategy: str) -> pd.DataFrame:
    df = pd.DataFrame({"smiles": smiles})
    if strategy == "RDKit descriptors":
        feat = calculate_descriptors_dataframe(df, smiles_col="smiles", custom_descriptors=False)
    elif strategy == "Morgan fingerprints":
        feat = generate_fingerprints_dataframe(df["smiles"].tolist(), method="morgan")
    elif strategy == "MACCS fingerprints":
        feat = generate_fingerprints_dataframe(df["smiles"].tolist(), method="maccs")
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat


def list_models(model_dir: Path | None = None) -> list[Path]:
    base = model_dir or MODEL_DIR
    paths = []
    if base.exists():
        for ext in ("*.joblib", "*.pkl", "*.pickle"):
            paths.extend(base.rglob(ext))
    try:
        saved = list_saved_models(str(base)) if base.exists() else []
        for item in saved:
            p = Path(item["model_path"]) if isinstance(item, dict) and "model_path" in item else None
            if p and p.exists():
                paths.append(p)
    except Exception:
        pass
    return sorted(set(paths))


def load_model_any(path: Path) -> Any:
    try:
        return load_model(str(path))
    except Exception:
        with path.open("rb") as f:
            return pickle.load(f)


def predict_with_model(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict"):
        return np.asarray(model.predict(X))
    raise TypeError("Model object has no predict method")


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    if pd.api.types.is_numeric_dtype(y_true):
        return evaluate_model(y_true.to_numpy(), np.asarray(y_pred))
    metrics, _, _, _ = evaluate_classification_model(y_true.to_numpy(), np.asarray(y_pred), verbose=False)
    return metrics
