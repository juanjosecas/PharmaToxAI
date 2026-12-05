"""
Neural network model persistence utilities for saving and loading trained PyTorch models.

This module provides functions to save and load complete neural network experiments,
including PyTorch models, data, scaler, metrics, and metadata. Analogous to model_persistence.py
but tailored for PyTorch-based neural networks.

Supports both regression and classification models with automatic format detection.
"""

from __future__ import annotations

import os
import json
import pickle
import socket
import zipfile
import platform
from datetime import datetime
from typing import Dict, Any, Optional, Union

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd


def _check_torch():
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError("PyTorch is required. Install with: pip install torch")


def _json_safe(obj: Any) -> Any:
    """Convert non-serializable objects to JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (set, frozenset)):
        return list(obj)
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, (datetime, type(None))):
        return str(obj) if obj is not None else None
    elif hasattr(obj, "__dict__"):
        return str(obj)
    return obj


def save_nn_model(
    model: torch.nn.Module,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_df: pd.DataFrame = None,
    test_df: pd.DataFrame = None,
    X_train_rfe: pd.DataFrame = None,
    X_test_rfe: pd.DataFrame = None,
    output_path: str = "saved_nn_models",
    model_name: str = None,
    scaler: Any = None,
    artifact: Dict[str, Any] = None,
    metrics: Dict[str, Any] = None,
    feature_names: list = None,
    metadata: Dict[str, Any] = None,
    compress: bool = False,
    task_type: str = None,
) -> Dict[str, str]:
    """
    Save a trained neural network model with all artifacts and metadata.
    
    Saves the PyTorch model, training/test data, scaler, metrics, and comprehensive
    metadata in an organized directory structure. Optionally creates a compressed
    archive or portable package.
    
    Args:
        model: Trained PyTorch neural network model (torch.nn.Module)
        X_train: Training feature matrix (pandas DataFrame)
        X_test: Test feature matrix (pandas DataFrame)
        y_train: Training targets (pandas Series)
        y_test: Test targets (pandas Series)
        train_df: Original training dataframe with all columns (optional)
        test_df: Original test dataframe with all columns (optional)
        output_path: Directory where to save the model (default: 'saved_nn_models')
        model_name: Name for the model (default: auto-generated from timestamp)
        scaler: Preprocessing scaler object (optional, joblib-compatible)
        artifact: Dictionary from train_nn_regression/train_nn_classification (optional)
        metrics: Performance metrics dictionary (optional)
        feature_names: List of feature names (default: inferred from X_train)
        metadata: Additional metadata to save (optional)
        compress: If True, create a compressed .zip archive
        task_type: Task type ('regression' or 'classification', auto-detected if not provided)
        X_train_rfe: Training features after RFE (optional)
        X_test_rfe: Test features after RFE (optional)

    Returns:
        Dictionary with paths to all saved files
        
    Example:
        >>> from pharmatoxai.nn_training import train_nn_regression
        >>> from pharmatoxai.nn_model_persistence import save_nn_model
        >>> artifact = train_nn_regression(X_train, y_train)
        >>> saved = save_nn_model(
        ...     model=artifact['model'],
        ...     X_train=X_train, X_test=X_test,
        ...     y_train=y_train, y_test=y_test,
        ...     output_path='models/my_nn_model',
        ...     artifact=artifact
        ... )
        >>> print(f"Model saved to: {saved['model']}")
    """
    torch = _check_torch()
    os.makedirs(output_path, exist_ok=True)
    
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"nn_model_{timestamp}"
    
    full_path = os.path.join(output_path, model_name)
    os.makedirs(full_path, exist_ok=True)
    
    # Detect task type if not provided
    if task_type is None:
        task_type = artifact.get("task", "unknown") if artifact else "unknown"
    
    saved_files = {}
    
    # 1. Save PyTorch model
    model_path = os.path.join(full_path, "model.pth")
    torch.save(model.state_dict(), model_path)
    saved_files["model"] = model_path
    
    # Also save model architecture info
    model_arch_path = os.path.join(full_path, "model_arch.pkl")
    pickle.dump({
        "class_name": model.__class__.__name__,
        "module_name": model.__class__.__module__,
    }, open(model_arch_path, "wb"))
    saved_files["model_arch"] = model_arch_path
    
    # 2. Save data
    X_train_df = pd.DataFrame(X_train) if not isinstance(X_train, pd.DataFrame) else X_train
    X_test_df = pd.DataFrame(X_test) if not isinstance(X_test, pd.DataFrame) else X_test
    
    X_train_df.to_csv(os.path.join(full_path, "X_train.csv"), index=False)
    X_test_df.to_csv(os.path.join(full_path, "X_test.csv"), index=False)
    pd.DataFrame({"target": y_train}).to_csv(os.path.join(full_path, "y_train.csv"), index=False)
    pd.DataFrame({"target": y_test}).to_csv(os.path.join(full_path, "y_test.csv"), index=False)

    if X_train_rfe is not None:
        X_train_rfe.to_csv(os.path.join(full_path, "X_train_rfe.csv"), index=False)
        saved_files["X_train_rfe"] = os.path.join(full_path, "X_train_rfe.csv")
    if X_test_rfe is not None:
        X_test_rfe.to_csv(os.path.join(full_path, "X_test_rfe.csv"), index=False)
        saved_files["X_test_rfe"] = os.path.join(full_path, "X_test_rfe.csv")
    
    if train_df is not None:
        train_df.to_csv(os.path.join(full_path, "train_df.csv"), index=False)
        saved_files["train_df"] = os.path.join(full_path, "train_df.csv")
    
    if test_df is not None:
        test_df.to_csv(os.path.join(full_path, "test_df.csv"), index=False)
        saved_files["test_df"] = os.path.join(full_path, "test_df.csv")

    # also save scaled data if available (for reproducibility and AD analysis)
    if scaler is not None and hasattr(scaler, "transform"):
        # NN trainers fit on arrays; preserve DataFrames only for scalers
        # actually fitted with feature names (also supports external scalers).
        named_scaler = hasattr(scaler, "feature_names_in_")
        X_train_scaled = scaler.transform(X_train_df if named_scaler else X_train_df.to_numpy())
        X_test_scaled = scaler.transform(X_test_df if named_scaler else X_test_df.to_numpy())
        # set_output(transform="pandas") may return x0/x1 column labels for
        # array-fitted scalers. Rebuild positionally to avoid label alignment.
        pd.DataFrame(np.asarray(X_train_scaled), columns=feature_names).to_csv(os.path.join(full_path, "X_train_scaled.csv"), index=False)
        pd.DataFrame(np.asarray(X_test_scaled), columns=feature_names).to_csv(os.path.join(full_path, "X_test_scaled.csv"), index=False)
        saved_files.update({
            "X_train_scaled": f"{full_path}/X_train_scaled.csv",
            "X_test_scaled": f"{full_path}/X_test_scaled.csv",
        })
        
    saved_files.update({
        "X_train": f"{full_path}/X_train.csv",
        "X_test": f"{full_path}/X_test.csv",
        "y_train": f"{full_path}/y_train.csv",
        "y_test": f"{full_path}/y_test.csv",
    })
    
    # 3. Save scaler
    if scaler is not None:
        import joblib
        joblib.dump(scaler, os.path.join(full_path, "scaler.pkl"))
        saved_files["scaler"] = os.path.join(full_path, "scaler.pkl")
    
    # 4. Save metrics
    if metrics is not None:
        with open(os.path.join(full_path, "metrics.pkl"), "wb") as f:
            pickle.dump(metrics, f)
        saved_files["metrics"] = os.path.join(full_path, "metrics.pkl")
        
        metrics_json_path = os.path.join(full_path, "metrics.json")
        with open(metrics_json_path, "w") as f:
            json.dump(_json_safe(metrics), f, indent=2, default=str)
        saved_files["metrics_json"] = metrics_json_path
    
    # 5. Save artifact if provided
    if artifact is not None:
        artifact_path = os.path.join(full_path, "artifact.pkl")
        # Create a serializable copy (exclude model object)
        artifact_save = {k: v for k, v in artifact.items() if k != "model"}
        with open(artifact_path, "wb") as f:
            pickle.dump(artifact_save, f)
        saved_files["artifact"] = artifact_path
    
    # 6. Metadata
    meta_path = os.path.join(full_path, "metadata.json")
    saved_files["metadata"] = meta_path
    
    full_metadata = {
        "model_name": model_name,
        "task_type": task_type,
        "model_class": model.__class__.__name__,
        "model_module": model.__class__.__module__,
        "n_features": X_train_df.shape[1],
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "feature_names": feature_names if feature_names else X_train_df.columns.tolist(),
        "model_state_dict_keys": list(model.state_dict().keys()),
        "model_architecture": {
            "class_name": model.__class__.__name__,
            "module_name": model.__class__.__module__,
        },
        "timestamp": datetime.now().isoformat(),
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        },
        "saved_files": saved_files,
        "has_scaler": scaler is not None,
        "has_artifact": artifact is not None,
        "has_metrics": metrics is not None,
    }
    
    if artifact is not None:
        full_metadata["artifact_info"] = {
            "model_config": artifact.get("model_config", {}),
            "preprocessing": _json_safe(artifact.get("preprocessing", {})),
            "training": artifact.get("training", {}),
            "performance": artifact.get("performance", {}),
        }
    
    if metadata:
        full_metadata.update(metadata)
    
    with open(meta_path, "w") as f:
        json.dump(full_metadata, f, indent=2, default=str)
    
    # 7. Compression (optional)
    if compress:
        zip_path = f"{full_path}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, _, files in os.walk(full_path):
                for file in files:
                    fp = os.path.join(root, file)
                    zipf.write(fp, os.path.relpath(fp, full_path))
        saved_files["compressed"] = zip_path
    
    # package all as pkl for easy loading (optional)
    package_path = os.path.join(full_path, f"{model_name}_package.pkl")

    with open(package_path, "wb") as f:
        pickle.dump({
            "model_state_dict": model.state_dict(),
            "model_architecture": {
                "class_name": model.__class__.__name__,
                "module_name": model.__class__.__module__,
            },
            "scaler": scaler,
            "metrics": metrics,
            "metadata": full_metadata,
        }, f)

    saved_files["package"] = package_path

    return saved_files


def load_nn_model(
    model_path: str,
    model_class: Any = None,
    load_data: bool = True,
    load_scaler: bool = True,
    load_artifact: bool = False,
    load_metrics: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load a saved neural network model with optional artifacts.
    
    Args:
        model_path: Path to the saved model directory
        model_class: PyTorch model class to reconstruct (required if not saved)
        load_data: If True, include X_train, X_test, y_train, y_test
        load_scaler: If True, include scaler when available
        load_artifact: If True, include artifact dictionary
        load_metrics: If True, include saved metrics
        verbose: If True, print loading information
        
    Returns:
        Dictionary containing loaded components
        
    Example:
        >>> from pharmatoxai.nn_model_persistence import load_nn_model
        >>> from pharmatoxai.nn_models import create_mlp_regressor
        >>> loaded = load_nn_model(
        ...     'models/my_nn_model',
        ...     model_class=create_mlp_regressor(input_dim=100)
        ... )
        >>> model = loaded['model']
        >>> metrics = loaded.get('metrics', {})
    """
    torch = _check_torch()
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    # Load metadata
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Load model state
    model_pth_path = os.path.join(model_path, "model.pth")
    if not os.path.exists(model_pth_path):
        raise FileNotFoundError(f"Model file not found: {model_pth_path}")
    
    if model_class is None:
        raise ValueError("model_class is required to load PyTorch models")
    
    # Create model instance and load state
    model = model_class
    if hasattr(model, "state_dict"):
        model.load_state_dict(torch.load(model_pth_path, map_location="cpu"))
    else:
        raise ValueError("model_class must be a torch.nn.Module")
    
    model.eval()
    
    loaded = {
        "metadata": metadata,
        "model": model,
    }
    
    # Load data
    if load_data:
        for key in ("X_train", "X_test", "y_train", "y_test", "train_df", "test_df"):
            csv_path = os.path.join(model_path, f"{key}.csv")
            if os.path.exists(csv_path):
                loaded[key] = pd.read_csv(csv_path)
    
    # Load scaler
    if load_scaler:
        scaler_path = os.path.join(model_path, "scaler.pkl")
        if os.path.exists(scaler_path):
            import joblib
            loaded["scaler"] = joblib.load(scaler_path)
    
    # Load artifact
    if load_artifact:
        artifact_path = os.path.join(model_path, "artifact.pkl")
        if os.path.exists(artifact_path):
            with open(artifact_path, "rb") as f:
                loaded["artifact"] = pickle.load(f)
    
    # Load metrics
    if load_metrics:
        metrics_path = os.path.join(model_path, "metrics.pkl")
        if os.path.exists(metrics_path):
            with open(metrics_path, "rb") as f:
                loaded["metrics"] = pickle.load(f)
    
    if verbose:
        print(f"[load_nn_model] Loaded model: {metadata.get('model_name', 'Unknown')}")
        print(f"[load_nn_model] Task: {metadata.get('task_type', 'Unknown')}")
        print(f"[load_nn_model] Features: {metadata.get('n_features', 'Unknown')}")
        print(f"[load_nn_model] Loaded components: {', '.join(loaded.keys())}")
    
    return loaded


def validate_nn_model_features(
    model_path: str,
    X_new: pd.DataFrame,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Validate that new data has the same features as the trained model.
    
    Args:
        model_path: Path to the saved model directory
        X_new: New feature data to validate
        verbose: If True, print validation results
        
    Returns:
        Dictionary with validation results (missing, extra, valid features)
        
    Example:
        >>> from pharmatoxai.nn_model_persistence import validate_nn_model_features
        >>> result = validate_nn_model_features('models/my_nn_model', X_new)
        >>> if result['is_valid']:
        ...     print("Features are compatible!")
    """
    # Load metadata
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata not found: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    expected_features = metadata.get("feature_names", [])
    actual_features = list(X_new.columns)
    
    missing = [f for f in expected_features if f not in actual_features]
    extra = [f for f in actual_features if f not in expected_features]
    valid = [f for f in expected_features if f in actual_features]
    
    result = {
        "is_valid": len(missing) == 0 and len(extra) == 0,
        "expected_features": expected_features,
        "actual_features": actual_features,
        "missing_features": missing,
        "extra_features": extra,
        "valid_features": valid,
        "n_expected": len(expected_features),
        "n_actual": len(actual_features),
        "n_valid": len(valid),
    }
    
    if verbose:
        print(f"[validate_nn_model_features] Expected: {len(expected_features)} features")
        print(f"[validate_nn_model_features] Actual: {len(actual_features)} features")
        print(f"[validate_nn_model_features] Valid: {len(valid)} features")
        if missing:
            print(f"[validate_nn_model_features] Missing: {missing}")
        if extra:
            print(f"[validate_nn_model_features] Extra: {extra}")
    
    return result


def list_saved_nn_models(
    model_path: str = "saved_nn_models",
    task_type: Optional[str] = None,
) -> pd.DataFrame:
    """
    List all saved neural network models in a directory.
    
    Args:
        model_path: Base directory where models are saved
        task_type: Filter by task type ('regression', 'classification', or None for all)
        
    Returns:
        DataFrame with model information
    """
    if not os.path.isdir(model_path):
        return pd.DataFrame()
    
    models = []
    
    for model_dir in os.listdir(model_path):
        full_path = os.path.join(model_path, model_dir)
        if not os.path.isdir(full_path):
            continue
        
        meta_path = os.path.join(full_path, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        
        try:
            with open(meta_path, "r") as f:
                metadata = json.load(f)
            
            task = metadata.get("task_type", "unknown")
            if task_type and task != task_type:
                continue
            
            models.append({
                "model_name": metadata.get("model_name", model_dir),
                "task_type": task,
                "n_features": metadata.get("n_features", None),
                "n_train_samples": metadata.get("n_train_samples", None),
                "n_test_samples": metadata.get("n_test_samples", None),
                "timestamp": metadata.get("timestamp", None),
                "path": full_path,
            })
        except Exception as e:
            if verbose:
                print(f"Warning: Could not read {model_dir}: {e}")
    
    return pd.DataFrame(models)


def get_nn_model_info(
    model_path: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Get model information without loading the full model.
    
    Args:
        model_path: Path to the saved model directory
        verbose: If True, print information
        
    Returns:
        Dictionary with model metadata
    """
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata not found: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    if verbose:
        print(f"Model: {metadata.get('model_name', 'Unknown')}")
        print(f"Task: {metadata.get('task_type', 'Unknown')}")
        print(f"PyTorch model class: {metadata.get('model_class', 'Unknown')}")
        print(f"Features: {metadata.get('n_features', 'Unknown')}")
        print(f"Training samples: {metadata.get('n_train_samples', 'Unknown')}")
        print(f"Test samples: {metadata.get('n_test_samples', 'Unknown')}")
        print(f"Timestamp: {metadata.get('timestamp', 'Unknown')}")
    
    return metadata
