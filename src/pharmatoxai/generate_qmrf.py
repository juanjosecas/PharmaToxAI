"""Minimal QMRF report helpers for QSAR/QSPR models."""

from __future__ import annotations

import json
import platform
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from pharmatoxai.evaluation import (
    calculate_classification_metrics,
    calculate_metrics,
    explain_with_shap,
)


def _package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def _is_missing_scalar(value: Any) -> bool:
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if _is_missing_scalar(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_qmrf_metadata(
    model_name: str,
    authors: list[str] | str | None = None,
    endpoint: str | None = None,
    report_date: str | None = None,
    software: str = "PharmaToxAI",
    software_version: str | None = None,
) -> dict[str, Any]:
    """Build QMRF metadata."""
    if isinstance(authors, str):
        authors = [authors]

    return {
        "model_name": model_name,
        "authors": authors or [],
        "date": report_date or date.today().isoformat(),
        "endpoint": endpoint,
        "software": software,
        "software_version": software_version or _package_version("pharmatoxai"),
        "python_version": platform.python_version(),
    }


def summarize_dataset(
    df: pd.DataFrame,
    target_col: str,
    smiles_col: str | None = None,
) -> dict[str, Any]:
    """Summarize source dataset information."""
    if target_col not in df.columns:
        raise ValueError(f"target_col not found: {target_col}")

    target = df[target_col]
    smiles_present = smiles_col in df.columns if smiles_col else False

    target_info: dict[str, Any] = {
        "name": target_col,
        "dtype": str(target.dtype),
        "missing_values": int(target.isna().sum()),
        "n_unique": int(target.nunique(dropna=True)),
    }
    if pd.api.types.is_numeric_dtype(target):
        target_info.update(
            {
                "min": target.min(skipna=True),
                "max": target.max(skipna=True),
                "mean": target.mean(skipna=True),
                "median": target.median(skipna=True),
            }
        )

    return _json_safe(
        {
            "n_compounds": int(len(df)),
            "n_columns": int(df.shape[1]),
            "missing_values": df.isna().sum().to_dict(),
            "smiles_col": smiles_col,
            "smiles_present": smiles_present,
            "n_missing_smiles": int(df[smiles_col].isna().sum())
            if smiles_present
            else None,
            "target": target_info,
        }
    )


def summarize_split(train_idx: Any, test_idx: Any) -> dict[str, Any]:
    """Summarize train/test split sizes."""
    n_train = len(train_idx)
    n_test = len(test_idx)
    total = n_train + n_test

    return {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_total": int(total),
        "train_fraction": float(n_train / total) if total else None,
        "test_fraction": float(n_test / total) if total else None,
    }


def summarize_model(model: Any) -> dict[str, Any]:
    """Summarize model type and hyperparameters."""
    params = model.get_params(deep=False) if hasattr(model, "get_params") else {}
    random_state = params.get("random_state")

    if random_state is None and hasattr(model, "get_params"):
        for key, value in model.get_params(deep=True).items():
            if key.endswith("random_state") and value is not None:
                random_state = value
                break

    return _json_safe(
        {
            "model_type": f"{type(model).__module__}.{type(model).__name__}",
            "hyperparameters": params,
            "random_state": random_state,
        }
    )


def summarize_descriptors(X_train: pd.DataFrame) -> dict[str, Any]:
    """Summarize descriptor names and ranges."""
    X_df = pd.DataFrame(X_train)
    ranges = {}
    for col in X_df.columns:
        values = pd.to_numeric(X_df[col], errors="coerce")
        ranges[str(col)] = {
            "min": values.min(skipna=True),
            "max": values.max(skipna=True),
        }

    return _json_safe(
        {
            "n_descriptors": int(X_df.shape[1]),
            "descriptor_names": [str(col) for col in X_df.columns],
            "ranges": ranges,
        }
    )


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_proba: Any | None = None,
    average: str = "binary",
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix."""
    metrics = calculate_classification_metrics(
        np.asarray(y_true),
        np.asarray(y_pred),
        None if y_proba is None else np.asarray(y_proba),
        average=average,
    )
    labels = sorted(pd.Series(y_true).dropna().unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return _json_safe(
        {
            "metrics": metrics,
            "confusion_matrix": cm,
            "labels": labels,
        }
    )


def compute_regression_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Compute regression metrics."""
    return _json_safe(calculate_metrics(np.asarray(y_true), np.asarray(y_pred)))


def compute_ad_distance(
    X_train: pd.DataFrame,
    X_new: pd.DataFrame,
    threshold: float | None = None,
    manage_nans: str = "median", # "mean", "median", "drop", "mode", "zero"
) -> dict[str, Any]:
    """Compute nearest-neighbor distance applicability-domain flags."""
    X_train_df = pd.DataFrame(X_train)
    X_new_df = pd.DataFrame(X_new, columns=X_train_df.columns)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_new_scaled = scaler.transform(X_new_df)

    if len(X_train_df) < 1:
        raise ValueError("X_train must contain at least one row")
    
    # we need to manage NaNs before fitting NearestNeighbors, otherwise it will fail. We can impute them with the mean/median/mode/zero or drop those samples. For simplicity, we'll just drop them here, but in a real implementation you might want to be more sophisticated.
    if manage_nans == "mean":
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy="mean")
        X_train_scaled = imputer.fit_transform(X_train_scaled)
        X_new_scaled = imputer.transform(X_new_scaled)
    elif manage_nans == "median":
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy="median")
        X_train_scaled = imputer.fit_transform(X_train_scaled)
        X_new_scaled = imputer.transform(X_new_scaled)
    elif manage_nans == "mode":
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy="most_frequent")
        X_train_scaled = imputer.fit_transform(X_train_scaled)
        X_new_scaled = imputer.transform(X_new_scaled)
    elif manage_nans == "zero":
        X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)
        X_new_scaled = np.nan_to_num(X_new_scaled, nan=0.0)
    elif manage_nans == "drop":
        train_mask = ~np.isnan(X_train_scaled).any(axis=1)
        new_mask = ~np.isnan(X_new_scaled).any(axis=1)
        X_train_scaled = X_train_scaled[train_mask]
        X_new_scaled = X_new_scaled[new_mask]
    else:
        raise ValueError(f"Invalid manage_nans option: {manage_nans}")
    
    n_train_neighbors = min(2, len(X_train_df))
    nn = NearestNeighbors(n_neighbors=n_train_neighbors)
    nn.fit(X_train_scaled)
    train_distances, _ = nn.kneighbors(X_train_scaled)
    calibration_distances = (
        train_distances[:, 1] if n_train_neighbors == 2 else train_distances[:, 0]
    )

    threshold_source = "provided"
    if threshold is None:
        threshold = float(np.quantile(calibration_distances, 0.95))
        threshold_source = "train_95th_percentile"

    new_nn = NearestNeighbors(n_neighbors=1)
    new_nn.fit(X_train_scaled)
    distances, _ = new_nn.kneighbors(X_new_scaled)
    distances = distances[:, 0]
    in_ad = distances <= threshold

    return _json_safe(
        {
            "method": "standardized_nearest_neighbor_distance",
            "threshold": threshold,
            "threshold_source": threshold_source,
            "distances": distances,
            "in_ad": in_ad,
            "n_in_ad": int(in_ad.sum()),
            "n_out_of_ad": int((~in_ad).sum()),
            "fraction_in_ad": float(in_ad.mean()) if len(in_ad) else None,
        }
    )


def summarize_shap_values(
    shap_values: Any,
    feature_names: list[str] | None = None,
    top_n: int | None = 20,
) -> dict[str, Any]:
    """Summarize mean absolute SHAP contribution per feature."""
    values = np.asarray(shap_values)
    if values.ndim == 3:
        values = values.mean(axis=0)
    if values.ndim != 2:
        raise ValueError("shap_values must be a 2D array or a class-wise 3D array")

    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(values.shape[1])]
    if len(feature_names) != values.shape[1]:
        raise ValueError("feature_names length must match shap_values columns")

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.abs(values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    if top_n is not None:
        importance = importance.head(top_n)

    return _json_safe(
        {
            "method": "mean_absolute_shap",
            "top_n": top_n,
            "feature_importance": importance.to_dict(orient="records"),
        }
    )


def compute_shap_summary(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str] | None = None,
    sample_size: int = 100,
    top_n: int | None = 20,
) -> dict[str, Any]:
    """Compute SHAP values with the existing repo utility and summarize them."""
    shap_result = explain_with_shap(
        model=model,
        X_train=X_train,
        X_test=X_test,
        feature_names=feature_names,
        sample_size=sample_size,
        plot_types=[],
    )
    return summarize_shap_values(
        shap_result.get("shap_values"),
        feature_names=feature_names or list(pd.DataFrame(X_train).columns),
        top_n=top_n,
    )


def generate_qmrf_report(
    model: Any,
    X_train: pd.DataFrame,
    y_train: Any | None = None,
    X_test: pd.DataFrame | None = None,
    y_test: Any | None = None,
    y_pred: Any | None = None,
    y_proba: Any | None = None,
    df: pd.DataFrame | None = None,
    target_col: str | None = None,
    smiles_col: str | None = None,
    train_idx: Any | None = None,
    test_idx: Any | None = None,
    model_name: str = "QSAR model",
    authors: list[str] | str | None = None,
    endpoint: str | None = None,
    task_type: str = "regression",
    classification_average: str = "binary",
    shap_values: Any | None = None,
    shap_summary: dict[str, Any] | None = None,
    ad_threshold: float | None = None,
    X_ad: pd.DataFrame | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine QMRF report sections into one dictionary."""
    report: dict[str, Any] = {
        "metadata": build_qmrf_metadata(
            model_name=model_name,
            authors=authors,
            endpoint=endpoint,
        ),
        "model": summarize_model(model),
        "descriptors": summarize_descriptors(X_train),
        "oecd_principles": {
            "defined_endpoint": endpoint,
            "unambiguous_algorithm": True,
            "applicability_domain": X_ad is not None or X_test is not None,
            "goodness_of_fit_validation": y_test is not None
            and (y_pred is not None or X_test is not None),
            "mechanistic_interpretation": shap_values is not None
            or shap_summary is not None,
        },
    }

    if df is not None and target_col is not None:
        report["dataset"] = summarize_dataset(df, target_col, smiles_col)

    if train_idx is not None and test_idx is not None:
        report["split"] = summarize_split(train_idx, test_idx)
    elif y_train is not None and y_test is not None:
        report["split"] = summarize_split(range(len(y_train)), range(len(y_test)))

    if y_test is not None:
        if y_pred is None:
            if X_test is None:
                raise ValueError("X_test is required when y_pred is not provided")
            y_pred = model.predict(X_test)
        if task_type == "classification":
            report["validation"] = compute_classification_metrics(
                y_test,
                y_pred,
                y_proba=y_proba,
                average=classification_average,
            )
        elif task_type == "regression":
            report["validation"] = compute_regression_metrics(y_test, y_pred)
        else:
            raise ValueError("task_type must be 'regression' or 'classification'")

    if X_ad is None:
        X_ad = X_test
    if X_ad is not None:
        report["applicability_domain"] = compute_ad_distance(
            X_train,
            X_ad,
            threshold=ad_threshold,
        )

    if shap_summary is not None:
        report["interpretability"] = _json_safe(shap_summary)
    elif shap_values is not None:
        report["interpretability"] = summarize_shap_values(
            shap_values,
            feature_names=list(pd.DataFrame(X_train).columns),
        )

    if extra:
        report["extra"] = _json_safe(extra)

    return _json_safe(report)


def export_qmrf(report_dict: dict[str, Any], path: str | Path) -> None:
    """Export a QMRF report as human-readable JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(report_dict), f, indent=2, ensure_ascii=False)

# export json to word or pdf
def generate_word_report(data, filename="report.docx"):
    import json
    from docx import Document
    from docx.shared import Inches
    doc = Document()
    
    # Encabezado principal
    doc.add_heading(f"QSAR Model Report: {data['metadata']['model_name']}", 0)
    
    # Sección 1: Metadatos
    doc.add_heading('1. Metadata', level=1)
    meta = data['metadata']
    p = doc.add_paragraph()
    p.add_run(f"Endpoint: ").bold = True
    p.add_run(meta['endpoint'])
    p.add_run(f"\nSoftware: ").bold = True
    p.add_run(f"{meta['software']} v{meta['software_version']}")
    
    # Sección 2: Performance (Tabla)
    doc.add_heading('2. Validation Metrics', level=1)
    metrics = data['validation']
    table = doc.add_table(rows=1, cols=2)
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Metric'
    hdr_cells[1].text = 'Value'
    
    for metric, value in metrics.items():
        row_cells = table.add_row().cells
        row_cells[0].text = str(metric)
        row_cells[1].text = f"{value:.4f}"

    # Sección 3: Interpretability
    doc.add_heading('3. Top Descriptors (SHAP)', level=1)
    for item in data['interpretability']['feature_importance'][:5]:
        doc.add_paragraph(f"{item['feature']}: {item['mean_abs_shap']:.6f}", style='List Bullet')

    doc.save(filename)

def generate_txt_report(data, filename="report.txt"):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"REPORT: {data['metadata']['model_name']}\n")
        f.write("="*40 + "\n")
        f.write(f"Date: {data['metadata']['date']}\n")
        f.write(f"Endpoint: {data['metadata']['endpoint']}\n\n")
        
        f.write("VALIDATION METRICS:\n")
        f.write("-" * 20 + "\n")
        for k, v in data['validation'].items():
            f.write(f"{k:12}: {v:.4f}\n")
            
        f.write("\nAPPLICABILITY DOMAIN:\n")
        f.write(f"Fraction in AD: {data['applicability_domain']['fraction_in_ad']:.2%}\n")

def convert_qmrf_to_doc(json_path, output_doc=["report.docx", "report.txt"]):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # detectar si es una lista o un string
    if isinstance(output_doc, str):
        output_doc = [output_doc]
    for doc in output_doc:
        if doc.endswith('.docx'):
            generate_word_report(data, filename=doc)
        elif doc.endswith('.txt'):
            generate_txt_report(data, filename=doc)
        else:
            print(f"Unsupported output format for {doc}, skipping.")