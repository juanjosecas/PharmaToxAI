"""
Model persistence utilities for saving and loading trained models.

This module provides functions to save and load complete QSAR/QSPR experiments,
including models, preprocessing pipelines, metadata, and all necessary artifacts
for reproducibility and deployment.

Supports both regression and classification models with automatic format detection.
"""

import os
import json
import pickle
import joblib
import socket
import zipfile
import platform
from datetime import datetime

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from typing import Dict, Any, Optional

import sklearn
import numpy as np
import pandas as pd


def _feature_names_from_fitted_model(model: Any) -> list:
    candidates = [
        model,
        getattr(model, "best_estimator_", None),
        getattr(model, "regressor_", None),
        getattr(model, "estimator_", None),
    ]
    for candidate in candidates:
        feature_names = getattr(candidate, "feature_names_in_", None)
        if feature_names is not None:
            return list(feature_names)
    return []


def _ordered_features(value):
    """Only accept explicit, unique, ordered strings (including numpy arrays)."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if any(not isinstance(name, str) or not name for name in value) or len(set(value)) != len(value):
        return None
    return list(value)


def fitted_predictor(model):
    """Unwrap a fitted search or target-transform wrapper, never a selector's estimator."""
    while True:
        fitted = getattr(model, "best_estimator_", None)
        if fitted is None:
            fitted = getattr(model, "regressor_", None)
        if fitted is None or fitted is model:
            return model
        model = fitted


def fitted_feature_schema(model, input_features):
    """Trace fitted selectors in order, without fitting or transforming any records."""
    original = _ordered_features(input_features)
    if original is None:
        raise ValueError("Invalid ordered model input feature names.")
    steps = []

    def trace(estimator, names, prefix=""):
        estimator = fitted_predictor(estimator)
        if getattr(estimator, "steps", None):
            final = estimator
            for name, step in estimator.steps:
                if step is None or isinstance(step, str) and step == "passthrough":
                    continue
                names, final = trace(step, names, prefix + name + ".")
                if names is None:
                    return None, final
            return names, final
        if not hasattr(estimator, "transform") and not hasattr(estimator, "fit_resample"):
            width = getattr(estimator, "n_features_in_", None)
            return (names if width is None or len(names) == width else None), estimator
        if hasattr(estimator, "fit_resample") and not hasattr(estimator, "transform"):
            return names, estimator
        output = None
        try:
            if hasattr(estimator, "get_support"):
                mask = list(estimator.get_support())
                if len(mask) == len(names):
                    output = [name for name, keep in zip(names, mask) if keep]
            elif hasattr(estimator, "get_feature_names_out"):
                output = _ordered_features(estimator.get_feature_names_out(names))
        except (AttributeError, ValueError, TypeError, RuntimeError):
            pass
        if output is None or any(name not in names for name in output):
            # No positional guesses for transformations with untraceable names.
            steps.append({"step": prefix.rstrip("."), "kind": type(estimator).__name__,
                          "inputFeatures": names, "outputFeatures": None, "removedFeatures": None})
            return None, estimator
        steps.append({"step": prefix.rstrip("."), "kind": type(estimator).__name__,
                      "inputFeatures": names, "outputFeatures": output,
                      "removedFeatures": [name for name in names if name not in output]})
        return output, estimator

    selected, final = trace(model, original)
    return {"version": 1, "inputFeatures": original, "selectedFeatures": selected,
            "removedFeatures": None if selected is None else [name for name in original if name not in selected],
            "steps": steps}, final


def save_model(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_df: pd.DataFrame = None,
    test_df: pd.DataFrame = None,
    output_path: str = "saved_models",
    model_name: str = None,
    scaler: Any = None,
    cv_results: Dict = None,
    ad_flags: pd.DataFrame = None,
    ad_thresholds: Dict = None,
    ad_artifacts: Dict = None,
    metrics: Dict[str, Any] = None,
    feature_names: list = None,
    metadata: Dict[str, Any] = None,
    compress: bool = False,
    portable_package: bool = False,
    package_path: str = None,
    task_type: str = None,
    feature_generator: Any = None, # "morgan", "rdkit", ·rdkit2d", "xtb", "custom", None
    output_format: Optional[str] = None,
    onnx_target_opset: Optional[int] = None,
) -> Dict[str, str]:
    import os
    import json
    import joblib
    import pickle
    import zipfile
    import sklearn
    import numpy as np
    import pandas as pd
    from datetime import datetime
    from sklearn.pipeline import Pipeline

    os.makedirs(output_path, exist_ok=True)

    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"model_{timestamp}"
    
    if task_type is None:
        # Asumiendo que _detect_task_type existe en tu scope
        task_type = _detect_task_type(model, y_train)
    
    full_path = os.path.join(output_path, model_name)
    os.makedirs(full_path, exist_ok=True)

    # for now the features generator are harcoded
    supported = {"rdkit2d", "rdkit_full", "mordred", "padel", "morgan", "maccs"}

    from pharmatoxai.gnn_models import GraphQSARRegressor
    from pharmatoxai.pyg_training import PyGRegressor
    if isinstance(model, PyGRegressor):
        if output_format is not None or scaler is not None or feature_generator is not None:
            raise ValueError("PyG uses raw SMILES; external scaling, featurization and ONNX unsupported")
        task_type = "regression"
        if ad_thresholds is None:
            ad_thresholds = getattr(model, "ad_thresholds_", None)
        if ad_artifacts is None:
            ad_artifacts = getattr(model, "ad_artifacts_", None)
        feature_names = [model.smiles_col]
        metadata = dict(metadata or {}, graph_schema="rdkit_onehot_v1", ad_space="gnn_embedding")
    if isinstance(model, GraphQSARRegressor):
        if compress or portable_package or output_format is not None:
            raise ValueError("GNN checkpoint does not support compression, portable_package or ONNX")
        return model.save(os.path.join(output_path, model_name))

    if feature_generator is not None:
        # feature_generator is a list of strings or a single string that indicates the type of feature generator used
        if isinstance(feature_generator, str):
            feature_generator = [feature_generator]


    if output_format is not None:
        output_format = str(output_format).lower().strip()
        if output_format != "onnx":
            raise ValueError("output_format must be None or 'onnx'")

    saved_files = {}
    
    # 1. Save model
    model_path = os.path.join(full_path, "model.pkl")
    joblib.dump(model, model_path)
    saved_files["model"] = model_path
    
    # 2. Save data
    X_train_df = pd.DataFrame(X_train) if not isinstance(X_train, pd.DataFrame) else X_train
    X_test_df = pd.DataFrame(X_test) if not isinstance(X_test, pd.DataFrame) else X_test
    original_input_feature_names = X_train_df.columns.tolist()
    model_feature_names = _feature_names_from_fitted_model(model)
    requested_feature_names = list(feature_names) if feature_names else []
    final_feature_names = (
        model_feature_names
        or requested_feature_names
        or original_input_feature_names
    )

    if final_feature_names and X_train_df.columns.tolist() != final_feature_names:
        missing_train = [f for f in final_feature_names if f not in X_train_df.columns]
        missing_test = [f for f in final_feature_names if f not in X_test_df.columns]
        if missing_train or missing_test:
            raise ValueError(
                "Cannot align saved feature matrices with model features. "
                f"Missing in X_train: {missing_train[:5]}; "
                f"missing in X_test: {missing_test[:5]}"
            )
        X_train_df = X_train_df[final_feature_names]
        X_test_df = X_test_df[final_feature_names]

    input_feature_names = X_train_df.columns.tolist()
    feature_schema = fitted_feature_schema(model, input_feature_names)[0] if _ordered_features(input_feature_names) else None

    onnx_info = None

    X_train_df.to_csv(os.path.join(full_path, "X_train.csv"), index=False)
    X_test_df.to_csv(os.path.join(full_path, "X_test.csv"), index=False)
    pd.DataFrame({"target": y_train}).to_csv(os.path.join(full_path, "y_train.csv"), index=False)
    pd.DataFrame({"target": y_test}).to_csv(os.path.join(full_path, "y_test.csv"), index=False)

    # conviene guardar los dataframes originales si se pasaron, para mantener toda la info (ej. SMILES)
    if train_df is not None:
        train_df.to_csv(os.path.join(full_path, "train_df.csv"), index=False)
        saved_files["train_df"] = os.path.join(full_path, "train_df.csv")
    else:
        print("No se proporcionó train_df, solo se guardarán X_train e y_train por separado.")
    if test_df is not None:
        test_df.to_csv(os.path.join(full_path, "test_df.csv"), index=False)
        saved_files["test_df"] = os.path.join(full_path, "test_df.csv")
    else:
        print("No se proporcionó test_df, solo se guardarán X_test e y_test por separado.")
    
    saved_files.update({
        "X_train": f"{full_path}/X_train.csv",
        "X_test": f"{full_path}/X_test.csv",
        "y_train": f"{full_path}/y_train.csv",
        "y_test": f"{full_path}/y_test.csv"
    })
    
    # 3, 4, 5. Scaler, CV, AD (Se mantiene igual que tu original)
    if scaler is not None:
        joblib.dump(scaler, os.path.join(full_path, "scaler.pkl"))
        saved_files["scaler"] = os.path.join(full_path, "scaler.pkl")
    
    if cv_results is not None:
        with open(os.path.join(full_path, "cv_results.pkl"), "wb") as f:
            pickle.dump(cv_results, f)
        saved_files["cv_results"] = os.path.join(full_path, "cv_results.pkl")

    if ad_flags is not None:
        ad_flags.to_csv(os.path.join(full_path, "ad_flags.csv"), index=False)
        saved_files["ad_flags"] = f"{full_path}/ad_flags.csv"
    
    if ad_thresholds is not None:
        with open(os.path.join(full_path, "ad_thresholds.pkl"), "wb") as f:
            pickle.dump(ad_thresholds, f)
        saved_files["ad_thresholds"] = os.path.join(full_path, "ad_thresholds.pkl")

    if ad_artifacts is not None:
        with open(os.path.join(full_path, "ad_artifacts.pkl"), "wb") as f:
            pickle.dump(ad_artifacts, f)
        saved_files["ad_artifacts"] = os.path.join(full_path, "ad_artifacts.pkl")

    if metrics is not None:
        metrics_path = os.path.join(full_path, "metrics.pkl")
        with open(metrics_path, "wb") as f:
            pickle.dump(metrics, f)
        saved_files["metrics"] = metrics_path

        metrics_json_path = os.path.join(full_path, "metrics.json")
        with open(metrics_json_path, "w") as f:
            json.dump(_json_safe(metrics), f, indent=2)
        saved_files["metrics_json"] = metrics_json_path
    
    # --- 6. DISECCIÓN DEL PIPELINE / MODELO ---
    pipeline_info = {}
    
    # Si el modelo es el resultado de un Grid/Random Search, extraemos el mejor estimador
    effective_model = model
    if hasattr(model, 'best_estimator_'):
        effective_model = model.best_estimator_
        pipeline_info['search_best_params'] = model.best_params_

    # Si es un Pipeline, extraemos los pasos y sus clases
    if isinstance(effective_model, Pipeline):
        pipeline_info['steps'] = [
            {"step_name": name, "class": type(obj).__name__} 
            for name, obj in effective_model.steps
        ]
        # Guardamos hiperparámetros de cada paso individualmente
        pipeline_info['step_params'] = {
            name: obj.get_params() for name, obj in effective_model.named_steps.items()
        }
    
    model_params = {}
    if hasattr(model, 'get_params'):
        try:
            model_params = model.get_params(deep=True)
        except: pass
    
    # --- 7. METADATA ---
    meta_path = os.path.join(full_path, "metadata.json")
    saved_files["metadata"] = meta_path

    full_metadata = {
        "model_name": model_name,
        "task_type": task_type,
        "model_class": type(model).__name__,
        "model_type": type(model).__name__,
        "pipeline_structure": pipeline_info, # Nueva info de la grilla interna
        "n_features": X_train_df.shape[1],
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "feature_names": input_feature_names,
        "input_features_required_by_pipeline": input_feature_names,
        "output_features_after_selection": feature_schema["selectedFeatures"] if feature_schema is not None else None,
        "removed_features_after_selection": feature_schema["removedFeatures"] if feature_schema is not None else None,
        "features_not_required_by_pipeline": [name for name in original_input_feature_names if name not in input_feature_names],
        "featureSchema": feature_schema,
        "features_available_before_selection": original_input_feature_names,
        "timestamp": datetime.now().isoformat(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "rdkit": globals().get('rdkit', {}).get('__version__', 'not_found')
        },
        "model_params": model_params,
        "saved_files": saved_files,
        "has_scaler": scaler is not None,
        "has_cv_results": cv_results is not None,
        "has_ad_info": ad_flags is not None or ad_thresholds is not None or ad_artifacts is not None,
        "has_metrics": metrics is not None,
        "has_onnx": onnx_info is not None,
        "onnx": onnx_info,
    }
    
    if metadata:
        full_metadata.update(metadata)

    full_metadata.update({
        "n_features": X_train_df.shape[1],
        "feature_names": input_feature_names,
        "input_features_required_by_pipeline": input_feature_names,
        "output_features_after_selection": feature_schema["selectedFeatures"] if feature_schema is not None else None,
        "removed_features_after_selection": feature_schema["removedFeatures"] if feature_schema is not None else None,
        "features_not_required_by_pipeline": [name for name in original_input_feature_names if name not in input_feature_names],
        "featureSchema": feature_schema,
        "features_available_before_selection": original_input_feature_names,
    })
    
    with open(meta_path, "w") as f:
        json.dump(full_metadata, f, indent=2, default=str)

    # Optional ONNX export is additive: native persistence above is always kept.
    if output_format == "onnx":
        onnx_path = os.path.join(full_path, "model.onnx")
        onnx_info = _export_model_onnx(
            model=model,
            X_reference=X_train_df,
            output_path=onnx_path,
            scaler=scaler,
            target_opset=onnx_target_opset,
        )
        saved_files["onnx"] = onnx_path
        full_metadata["has_onnx"] = True
        full_metadata["onnx"] = onnx_info
        full_metadata["saved_files"] = saved_files
        with open(meta_path, "w") as f:
            json.dump(full_metadata, f, indent=2, default=str)
    
    # 8. Compresión (Igual al original)
    if compress:
        zip_path = f"{full_path}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, _, files in os.walk(full_path):
                for file in files:
                    fp = os.path.join(root, file)
                    zipf.write(fp, os.path.relpath(fp, full_path))
        saved_files["compressed"] = zip_path

    if portable_package:
        package_file = save_model_package(
            model_path=full_path,
            package_path=package_path,
            verbose=False,
            data_components={"X_train": X_train_df, "X_test": X_test_df,
                             "y_train": pd.Series(y_train), "y_test": pd.Series(y_test),
                             **({"train_df": train_df} if train_df is not None else {}),
                             **({"test_df": test_df} if test_df is not None else {})},
        )
        saved_files["portable_package"] = package_file

    return saved_files


def _export_model_onnx(
    model: Any,
    X_reference: pd.DataFrame,
    output_path: str,
    scaler: Any = None,
    target_opset: Optional[int] = None,
) -> Dict[str, Any]:
    """Export a fitted sklearn-compatible model as one ONNX graph.

    If scaler is supplied separately and the fitted estimator is not already
    a Pipeline, the scaler and estimator are wrapped into a temporary Pipeline
    for export. The original Python model object is not modified.
    """
    try:
        from skl2onnx import to_onnx
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires optional dependencies. Install with "
            "pip install pharmatoxai[onnx], or install skl2onnx and onnx."
        ) from exc

    from sklearn.pipeline import Pipeline

    estimator = getattr(model, "best_estimator_", model)
    includes_external_scaler = False

    if scaler is not None:
        scaler_already_inside = (
            isinstance(estimator, Pipeline)
            and any(step is scaler for _, step in estimator.steps)
        )
        if not scaler_already_inside:
            estimator = Pipeline([
                ("external_scaler", scaler),
                ("model", estimator),
            ])
            includes_external_scaler = True

    X_df = (
        X_reference.copy()
        if isinstance(X_reference, pd.DataFrame)
        else pd.DataFrame(X_reference)
    )
    if X_df.empty:
        raise ValueError("X_reference must contain at least one row for ONNX export")

    try:
        X_numeric = X_df.apply(pd.to_numeric, errors="raise")
    except Exception as exc:
        raise ValueError(
            "ONNX export currently requires a numeric feature matrix. "
            "Convert categorical/string inputs before calling save_model()."
        ) from exc

    sample = X_numeric.iloc[: min(len(X_numeric), 10)].to_numpy(dtype=np.float32)

    kwargs = {}
    if target_opset is not None:
        kwargs["target_opset"] = int(target_opset)

    try:
        onnx_model = to_onnx(estimator, sample, **kwargs)
    except Exception as exc:
        raise ValueError(
            "Could not convert this fitted estimator/pipeline to ONNX. "
            "The sklearn model is still supported by normal PharmaToxAI "
            "persistence, but its estimator or preprocessing step may not have "
            "an skl2onnx converter."
        ) from exc

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    opsets = {
        str(item.domain or "ai.onnx"): int(item.version)
        for item in onnx_model.opset_import
    }

    return {
        "path": os.path.basename(output_path),
        "format": "onnx",
        "input_dtype": "float32",
        "n_features": int(sample.shape[1]),
        "feature_names": list(X_df.columns),
        "target_opset": None if target_opset is None else int(target_opset),
        "opsets": opsets,
        "includes_external_scaler": includes_external_scaler,
        "exported_estimator_class": type(estimator).__name__,
    }


def save_model_package(
    model_path: str,
    package_path: str = None,
    verbose: bool = True,
    data_components: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Save a complete saved-model directory as one portable pickle package.

    The package stores loaded Python objects plus the original saved files as
    relative-path byte payloads. It is portable because metadata paths are made
    relative to the package root instead of pointing to the original computer.

    Args:
        model_path: Directory produced by save_model().
        package_path: Output .pkl path. Defaults to '<model_path>.pkl'.
        verbose: If True, print package information.
        data_components: Optional original fitted data objects (preserves dtypes and indexes).

    Returns:
        Path to the portable package.
    """
    if not os.path.isdir(model_path):
        raise ValueError(f"model_path must be a saved model directory: {model_path}")

    if package_path is None:
        package_path = f"{model_path}.pkl"

    package_dir = os.path.dirname(os.path.abspath(package_path))
    if package_dir:
        os.makedirs(package_dir, exist_ok=True)

    loaded = load_model(
        model_path,
        load_data=True,
        load_scaler=True,
        load_cv_results=True,
        load_ad_info=True,
        load_metrics=True,
        verbose=False,
    )

    if data_components is not None:
        allowed = {"X_train", "X_test", "y_train", "y_test", "train_df", "test_df"}
        if not isinstance(data_components, dict) or set(data_components) - allowed:
            raise ValueError("Invalid original data components.")
        loaded.update(data_components)
    metadata = _portable_metadata(loaded.get("metadata", {}), model_path)
    loaded["metadata"] = metadata

    package_files = _collect_relative_file_bytes(model_path)
    package_files["metadata.json"] = json.dumps(metadata, indent=2, default=str).encode("utf-8")

    package = {
        "format": "pharmatoxai.model_package",
        "format_version": 1,
        "created_at": datetime.now().isoformat(),
        "metadata": metadata,
        "components": loaded,
        "files": package_files,
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
        },
    }

    with open(package_path, "wb") as f:
        pickle.dump(package, f, protocol=pickle.HIGHEST_PROTOCOL)

    if verbose:
        print(f"Portable model package saved at: {package_path}")
        print(f"Included files: {len(package['files'])}")

    return package_path


def load_model_package(
    package_path: str,
    extract_to: str = None,
    load_data: bool = True,
    load_scaler: bool = True,
    load_cv_results: bool = False,
    load_ad_info: bool = False,
    load_metrics: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load a portable model package created with save_model_package().

    Args:
        package_path: Path to the portable .pkl package.
        extract_to: Optional directory where original files are restored.
        load_data: If True, include X/y and original train/test dataframes.
        load_scaler: If True, include scaler when available.
        load_cv_results: If True, include cross-validation results.
        load_ad_info: If True, include AD flags and thresholds.
        load_metrics: If True, include saved metrics.
        verbose: If True, print loading information.

    Returns:
        Dictionary with the same shape as load_model(), plus optional metrics.
    """
    if not os.path.exists(package_path):
        raise FileNotFoundError(f"Portable package not found at: {package_path}")

    with open(package_path, "rb") as f:
        package = pickle.load(f)

    if not isinstance(package, dict) or package.get("format") != "pharmatoxai.model_package":
        raise ValueError(
            "The file is not a PharmaToxAI portable model package. "
            "Use load_pipeline/joblib.load for standalone model.pkl files."
        )

    components = package.get("components", {})
    loaded = {
        "metadata": package.get("metadata", components.get("metadata", {})),
        "model": components["model"],
    }

    if load_data:
        for key in ("X_train", "X_test", "y_train", "y_test", "train_df", "test_df"):
            if key in components:
                loaded[key] = components[key]

    if load_scaler and "scaler" in components:
        loaded["scaler"] = components["scaler"]

    if load_cv_results and "cv_results" in components:
        loaded["cv_results"] = components["cv_results"]

    if load_ad_info:
        for key in ("ad_flags", "ad_thresholds", "ad_artifacts"):
            if key in components:
                loaded[key] = components[key]

    if load_metrics and "metrics" in components:
        loaded["metrics"] = components["metrics"]

    if extract_to is not None:
        _extract_relative_file_bytes(package.get("files", {}), extract_to)
        loaded["extracted_path"] = extract_to

    if verbose:
        metadata = loaded["metadata"]
        print(f"Portable model package loaded: {metadata.get('model_name', 'Unknown')}")
        print(f"Task type: {metadata.get('task_type', 'Unknown')}")
        print(f"Model type: {metadata.get('model_class', metadata.get('model_type', 'Unknown'))}")
        print(f"Features: {metadata.get('n_features', 'Unknown')}")
        print(f"Loaded components: {', '.join(loaded.keys())}")

    return loaded


def load_model(
    model_path: str,
    load_data: bool = True,
    load_scaler: bool = True,
    load_cv_results: bool = False,
    load_ad_info: bool = False,
    load_metrics: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load a saved model with optional artifacts.
    
    This function loads a previously saved model and its associated artifacts.
    You can selectively load only the components you need.
    
    Args:
        model_path: Path to the saved model directory
        load_data: If True, load training and test data
        load_scaler: If True, load the preprocessing scaler
        load_cv_results: If True, load cross-validation results
        load_ad_info: If True, load applicability domain information
        verbose: If True, print loading information
        
    Returns:
        Dictionary containing loaded model and artifacts:
        - 'model': The trained model
        - 'X_train': Training features (if load_data=True)
        - 'X_test': Test features (if load_data=True)
        - 'y_train': Training target (if load_data=True)
        - 'y_test': Test target (if load_data=True)
        - 'scaler': Preprocessing scaler (if load_scaler=True and available)
        - 'cv_results': Cross-validation results (if load_cv_results=True and available)
        - 'ad_flags': Applicability domain flags (if load_ad_info=True and available)
        - 'ad_thresholds': AD thresholds (if load_ad_info=True and available)
        - 'metrics': Saved metrics (if load_metrics=True and available)
        - 'metadata': Model metadata
        
    Example:
        >>> loaded = load_model('models/my_qsar_model')
        >>> model = loaded['model']
        >>> X_test = loaded['X_test']
        >>> predictions = model.predict(X_test)
        
        >>> # Load only model and metadata
        >>> loaded = load_model(
        ...     'models/my_qsar_model',
        ...     load_data=False,
        ...     load_scaler=False
        ... )
    """
    if os.path.isfile(model_path):
        return load_model_package(
            model_path,
            load_data=load_data,
            load_scaler=load_scaler,
            load_cv_results=load_cv_results,
            load_ad_info=load_ad_info,
            load_metrics=load_metrics,
            verbose=verbose,
        )

    # Load metadata first
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    loaded = {"metadata": metadata}
    
    # Load model
    model_file = os.path.join(model_path, "model.pkl")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found at: {model_file}")
    
    loaded["model"] = joblib.load(model_file)
    
    # Load data if requested
    if load_data:
        x_train_path = os.path.join(model_path, "X_train.csv")
        x_test_path = os.path.join(model_path, "X_test.csv")
        y_train_path = os.path.join(model_path, "y_train.csv")
        y_test_path = os.path.join(model_path, "y_test.csv")
        
        if os.path.exists(x_train_path):
            loaded["X_train"] = pd.read_csv(x_train_path)
        if os.path.exists(x_test_path):
            loaded["X_test"] = pd.read_csv(x_test_path)
        if os.path.exists(y_train_path):
            loaded["y_train"] = pd.read_csv(y_train_path)["target"]
        if os.path.exists(y_test_path):
            loaded["y_test"] = pd.read_csv(y_test_path)["target"]

        train_df_path = os.path.join(model_path, "train_df.csv")
        test_df_path = os.path.join(model_path, "test_df.csv")
        if os.path.exists(train_df_path):
            loaded["train_df"] = pd.read_csv(train_df_path)
        if os.path.exists(test_df_path):
            loaded["test_df"] = pd.read_csv(test_df_path)
    
    # Load scaler if requested
    if load_scaler:
        scaler_path = os.path.join(model_path, "scaler.pkl")
        if os.path.exists(scaler_path):
            loaded["scaler"] = joblib.load(scaler_path)
    
    # Load CV results if requested
    if load_cv_results:
        cv_path = os.path.join(model_path, "cv_results.pkl")
        if os.path.exists(cv_path):
            with open(cv_path, "rb") as f:
                loaded["cv_results"] = pickle.load(f)
                if isinstance(loaded["cv_results"], dict) and "test_score" in loaded["cv_results"]:
                    loaded["cv_results"] = pd.DataFrame(loaded["cv_results"])

    # Load AD information if requested
    if load_ad_info:
        ad_flags_path = os.path.join(model_path, "ad_flags.csv")
        if os.path.exists(ad_flags_path):
            loaded["ad_flags"] = pd.read_csv(ad_flags_path)
        
        ad_thresholds_path = os.path.join(model_path, "ad_thresholds.pkl")
        if os.path.exists(ad_thresholds_path):
            with open(ad_thresholds_path, "rb") as f:
                loaded["ad_thresholds"] = pickle.load(f)

        ad_artifacts_path = os.path.join(model_path, "ad_artifacts.pkl")
        if os.path.exists(ad_artifacts_path):
            with open(ad_artifacts_path, "rb") as f:
                loaded["ad_artifacts"] = pickle.load(f)

    if load_metrics:
        metrics_path = os.path.join(model_path, "metrics.pkl")
        if os.path.exists(metrics_path):
            with open(metrics_path, "rb") as f:
                loaded["metrics"] = pickle.load(f)
    
    # Print summary if verbose
    if verbose:
        print(f"Model loaded successfully: {metadata.get('model_name', 'Unknown')}")
        print(f"Task type: {metadata.get('task_type', 'Unknown')}")
        print(f"Model type: {metadata.get('model_type', 'Unknown')}")
        print(f"Features: {metadata.get('n_features', 'Unknown')}")
        print(f"Train samples: {metadata.get('n_train_samples', 'Unknown')}")
        print(f"Test samples: {metadata.get('n_test_samples', 'Unknown')}")
        print(f"Saved on: {metadata.get('timestamp', 'Unknown')}")
        
        components = ["model", "metadata"]
        if "X_train" in loaded:
            components.append("data")
        if "scaler" in loaded:
            components.append("scaler")
        if "cv_results" in loaded:
            components.append("cv_results")
        if "ad_flags" in loaded or "ad_thresholds" in loaded:
            components.append("AD_info")
        if "metrics" in loaded:
            components.append("metrics")
        print(f"   Loaded components: {', '.join(components)}")
    
    return loaded


def save_pipeline(
    pipeline: Any,
    output_path: str,
    pipeline_name: str = None,
    metadata: Dict[str, Any] = None,
) -> str:
    """
    Save a preprocessing or modeling pipeline.
    
    This function saves a complete pipeline (e.g., sklearn Pipeline object)
    that includes preprocessing steps and/or models.
    
    Args:
        pipeline: sklearn Pipeline or similar object
        output_path: Directory where the pipeline will be saved
        pipeline_name: Name for the saved pipeline (auto-generated if None)
        metadata: Additional metadata to store
        
    Returns:
        Path to the saved pipeline file
        
    Example:
        >>> from sklearn.pipeline import Pipeline
        >>> from sklearn.preprocessing import StandardScaler
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> 
        >>> pipeline = Pipeline([
        ...     ('scaler', StandardScaler()),
        ...     ('model', RandomForestRegressor())
        ... ])
        >>> pipeline.fit(X_train, y_train)
        >>> 
        >>> path = save_pipeline(pipeline, 'pipelines', 'my_pipeline')
    """
    # Auto-generate pipeline name if not provided
    if pipeline_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pipeline_name = f"pipeline_{timestamp}"
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Save pipeline
    pipeline_path = os.path.join(output_path, f"{pipeline_name}.pkl")
    joblib.dump(pipeline, pipeline_path)
    
    # Build metadata
    pipeline_metadata = {
        "pipeline_name": pipeline_name,
        "pipeline_type": type(pipeline).__name__,
        "timestamp": datetime.now().isoformat(),
        "sklearn_version": sklearn.__version__,
    }
    
    # Add pipeline steps if available
    if hasattr(pipeline, 'steps'):
        pipeline_metadata["steps"] = [
            {"name": name, "type": type(step).__name__}
            for name, step in pipeline.steps
        ]
    
    # Add user metadata
    if metadata is not None:
        pipeline_metadata.update(metadata)
    
    # Save metadata
    meta_path = os.path.join(output_path, f"{pipeline_name}_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(pipeline_metadata, f, indent=2, default=str)
    
    print(f"Pipeline saved at: {pipeline_path}")
    print(f"Metadata saved at: {meta_path}")
    
    return pipeline_path


def load_pipeline(
    pipeline_path: str,
    verbose: bool = True,
) -> Any:
    """
    Load a saved pipeline.
    
    Args:
        pipeline_path: Path to the saved pipeline file (.pkl)
        verbose: If True, print loading information
        
    Returns:
        Loaded pipeline object
        
    Example:
        >>> pipeline = load_pipeline('pipelines/my_pipeline.pkl')
        >>> predictions = pipeline.predict(X_new)
    """
    if not os.path.exists(pipeline_path):
        raise FileNotFoundError(f"Pipeline file not found at: {pipeline_path}")
    
    pipeline = joblib.load(pipeline_path)
    
    # Try to load metadata
    base_path = pipeline_path.rsplit(".", 1)[0]
    meta_path = f"{base_path}_metadata.json"
    
    if verbose:
        print(f"✅ Pipeline loaded from: {pipeline_path}")
        
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                metadata = json.load(f)
            print(f"   Pipeline name: {metadata.get('pipeline_name', 'Unknown')}")
            print(f"   Pipeline type: {metadata.get('pipeline_type', 'Unknown')}")
            print(f"   Saved on: {metadata.get('timestamp', 'Unknown')}")
            
            if "steps" in metadata:
                print(f"   Pipeline steps:")
                for step in metadata["steps"]:
                    print(f"     - {step['name']}: {step['type']}")
    
    return pipeline


def list_saved_models(
    directory: str,
    task_type: Optional[str] = None,
) -> pd.DataFrame:
    """
    List all saved models in a directory.
    
    Args:
        directory: Directory to search for saved models
        task_type: Filter by task type ('regression', 'classification', or None for all)
        
    Returns:
        DataFrame with information about saved models
        
    Example:
        >>> models_df = list_saved_models('models')
        >>> print(models_df)
        
        >>> # Filter by task type
        >>> regression_models = list_saved_models('models', task_type='regression')
    """
    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return pd.DataFrame()
    
    models_info = []
    
    # Scan directory for model folders
    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        
        # Check if it's a directory with metadata
        if os.path.isdir(item_path):
            meta_path = os.path.join(item_path, "metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    metadata = json.load(f)
                
                # Filter by task type if specified
                if task_type is None or metadata.get("task_type") == task_type:
                    models_info.append({
                        "model_name": metadata.get("model_name", item),
                        "task_type": metadata.get("task_type", "Unknown"),
                        "model_type": metadata.get("model_type", "Unknown"),
                        "n_features": metadata.get("n_features", 0),
                        "n_train_samples": metadata.get("n_train_samples", 0),
                        "n_test_samples": metadata.get("n_test_samples", 0),
                        "timestamp": metadata.get("timestamp", "Unknown"),
                        "path": item_path,
                    })
    
    if not models_info:
        print(f"No models found in: {directory}")
        return pd.DataFrame()
    
    df = pd.DataFrame(models_info)
    df = df.sort_values("timestamp", ascending=False).reset_index(drop=True)
    
    return df


def delete_model(
    model_path: str,
    confirm: bool = True,
) -> bool:
    """
    Delete a saved model directory.
    
    Args:
        model_path: Path to the model directory to delete
        confirm: If True, ask for confirmation before deleting
        
    Returns:
        True if deletion was successful, False otherwise
        
    Example:
        >>> delete_model('models/old_model')
    """
    import shutil
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return False
    
    if not os.path.isdir(model_path):
        print(f"Path is not a directory: {model_path}")
        return False
    
    # Load metadata to show what will be deleted
    meta_path = os.path.join(model_path, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        model_name = metadata.get("model_name", "Unknown")
        task_type = metadata.get("task_type", "Unknown")
    else:
        model_name = os.path.basename(model_path)
        task_type = "Unknown"
    
    if confirm:
        print(f"About to delete model: {model_name} ({task_type})")
        print(f"Path: {model_path}")
        response = input("Are you sure? (yes/no): ")
        
        if response.lower() not in ["yes", "y"]:
            print("Deletion cancelled.")
            return False
    
    # Delete the directory
    shutil.rmtree(model_path)
    print(f"Model deleted: {model_path}")
    
    return True


def _json_safe(value: Any) -> Any:
    """Convert common scientific Python objects to JSON-serializable values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_list()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _portable_metadata(metadata: Dict[str, Any], model_path: str) -> Dict[str, Any]:
    portable = dict(metadata)
    saved_files = portable.get("saved_files", {})
    portable["saved_files"] = {
        key: _relative_to_model_path(path, model_path)
        for key, path in saved_files.items()
    }
    portable["portable_package"] = True
    portable["portable_note"] = (
        "saved_files are relative to the extracted package root when this "
        "metadata is loaded from a portable package."
    )
    return portable


def _relative_to_model_path(path: Any, model_path: str) -> Any:
    if not isinstance(path, str):
        return path
    try:
        return os.path.relpath(path, model_path).replace(os.sep, "/")
    except ValueError:
        return path


def _collect_relative_file_bytes(model_path: str) -> Dict[str, bytes]:
    files = {}
    for root, _, filenames in os.walk(model_path):
        for filename in filenames:
            file_path = os.path.join(root, filename)
            rel_path = os.path.relpath(file_path, model_path).replace(os.sep, "/")
            with open(file_path, "rb") as f:
                files[rel_path] = f.read()
    return files


def _extract_relative_file_bytes(files: Dict[str, bytes], extract_to: str) -> None:
    os.makedirs(extract_to, exist_ok=True)
    for rel_path, payload in files.items():
        # Older Windows packages may have backslash-separated paths.
        from pathlib import PureWindowsPath, PurePosixPath
        portable = PurePosixPath(rel_path.replace("\\", "/"))
        if portable.is_absolute() or PureWindowsPath(rel_path).drive or ".." in portable.parts or not portable.parts:
            raise ValueError(f"Unsafe path inside portable package: {rel_path}")
        normalized = os.path.join(*portable.parts)
        if normalized.startswith("..") or os.path.isabs(normalized):
            raise ValueError(f"Unsafe path inside portable package: {rel_path}")
        output_path = os.path.join(extract_to, normalized)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(payload)


def _detect_task_type(model: Any, y: pd.Series) -> str:
    """
    Auto-detect whether the task is regression or classification.
    
    Args:
        model: Trained model
        y: Target variable
        
    Returns:
        'regression' or 'classification'
    """
    # Check model type name
    model_type_name = type(model).__name__.lower()
    
    if 'classifier' in model_type_name or 'classification' in model_type_name:
        return 'classification'
    elif 'regressor' in model_type_name or 'regression' in model_type_name:
        return 'regression'
    
    # Check target variable type
    if hasattr(y, 'dtype'):
        if y.dtype == object or y.dtype.name == 'category':
            return 'classification'
        
        # Check if all values are integers and there are few unique values
        unique_values = len(pd.unique(y))
        if unique_values <= 20:  # Heuristic: likely classification if few unique values
            return 'classification'
    
    # Default to regression
    return 'regression'


def export_model_summary(
    model_path: str,
    output_file: str = None,
) -> str:
    """
    Export a human-readable summary of a saved model.
    
    Args:
        model_path: Path to the saved model directory
        output_file: Output file path (if None, prints to console)
        
    Returns:
        Summary as a string
        
    Example:
        >>> summary = export_model_summary('models/my_qsar_model')
        >>> print(summary)
        
        >>> # Save to file
        >>> export_model_summary('models/my_qsar_model', 'model_summary.txt')
    """
    # Load metadata
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Build summary
    summary_lines = [
        "=" * 70,
        "MODEL SUMMARY",
        "=" * 70,
        "",
        f"Model Name: {metadata.get('model_name', 'Unknown')}",
        f"Task Type: {metadata.get('task_type', 'Unknown')}",
        f"Model Type: {metadata.get('model_type', 'Unknown')}",
        "",
        "DATA INFORMATION:",
        f"  - Number of features: {metadata.get('n_features', 'Unknown')}",
        f"  - Training samples: {metadata.get('n_train_samples', 'Unknown')}",
        f"  - Test samples: {metadata.get('n_test_samples', 'Unknown')}",
        "",
        "METADATA:",
        f"  - Saved on: {metadata.get('timestamp', 'Unknown')}",
        f"  - scikit-learn version: {metadata.get('sklearn_version', 'Unknown')}",
        f"  - Has scaler: {metadata.get('has_scaler', False)}",
        f"  - Has CV results: {metadata.get('has_cv_results', False)}",
        f"  - Has AD info: {metadata.get('has_ad_info', False)}",
        "",
    ]
    
    # Add model parameters if available
    if "model_params" in metadata and metadata["model_params"]:
        summary_lines.append("MODEL PARAMETERS:")
        params = metadata["model_params"]
        
        # Show best params if available
        if "best_params" in params:
            summary_lines.append("  Best hyperparameters (from GridSearchCV):")
            for key, value in params["best_params"].items():
                summary_lines.append(f"    - {key}: {value}")
        else:
            # Show regular params (limit to important ones)
            important_params = [
                "n_estimators", "max_depth", "learning_rate", "alpha", "C",
                "random_state", "n_jobs"
            ]
            shown_params = {
                k: v for k, v in params.items()
                if k in important_params and not k.startswith("_")
            }
            if shown_params:
                for key, value in shown_params.items():
                    summary_lines.append(f"  - {key}: {value}")
        
        summary_lines.append("")
    
    # Add feature names if available and not too many
    if "feature_names" in metadata:
        n_features = len(metadata["feature_names"])
        if n_features <= 20:
            summary_lines.append("FEATURES:")
            for fname in metadata["feature_names"]:
                summary_lines.append(f"  - {fname}")
        else:
            summary_lines.append(f"FEATURES: {n_features} features (too many to list)")
        summary_lines.append("")
    
    summary_lines.append("=" * 70)
    
    summary_text = "\n".join(summary_lines)
    
    # Output to file or console
    if output_file:
        with open(output_file, "w") as f:
            f.write(summary_text)
        print(f"Summary saved to: {output_file}")
    else:
        print(summary_text)
    
    return summary_text
