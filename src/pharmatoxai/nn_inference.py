"""
Neural network inference utilities for making predictions with saved PyTorch models.

This module provides simple functions to load trained neural network models and make predictions
on new molecular data. Supports both regression and classification models. Analogous to inference.py
but tailored for PyTorch-based neural networks.
"""

from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Union, List, Tuple

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from pharmatoxai.nn_training import (
    handle_nn_feature_nans,
    predict_nn,
    predict_proba_nn,
)
from pharmatoxai.nn_model_persistence import (
    load_nn_model,
    validate_nn_model_features,
    get_nn_model_info,
)


def _metadata_preprocessing(metadata: Dict[str, Any]) -> Dict[str, Any]:
    return metadata.get("artifact_info", {}).get("preprocessing", {}) or {}


def _training_nan_fill_values(
    loaded: Dict[str, Any],
    expected_features: List[str],
    manage_nan: Optional[str],
) -> Optional[np.ndarray]:
    preprocessing = _metadata_preprocessing(loaded.get("metadata", {}))
    fill_values = preprocessing.get("nan_fill_values")
    if fill_values is not None:
        return np.asarray(fill_values, dtype=float)

    if manage_nan in {"median", "mean", "zero"} and "X_train" in loaded:
        X_train = loaded["X_train"]
        if expected_features and all(feat in X_train.columns for feat in expected_features):
            X_train = X_train[expected_features]
        _, info = handle_nn_feature_nans(
            X_train,
            manage_nan=manage_nan,
            allow_drop=False,
            return_info=True,
        )
        return info.get("fill_values")

    return None


def predict_nn_saved(
    model_path: str,
    X_new: pd.DataFrame,
    model_class: Any = None,
    return_proba: bool = False,
    device: Optional[str] = None,
    manage_nan: Optional[str] = None,
    verbose: bool = True,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Make predictions using a saved neural network model on new data.
    
    This function loads a saved model and makes predictions on new feature data.
    For classification models, can optionally return class probabilities.
    Automatically validates that input features match the trained model.
    
    Args:
        model_path: Path to the saved model directory
        X_new: Feature matrix for prediction (pandas DataFrame)
        model_class: PyTorch model class instance (required)
        return_proba: If True and model is classifier, return class probabilities
        device: Device to use for prediction ('cuda', 'cpu', or None for auto)
        manage_nan: NaN handling for X_new. If None, reuse training metadata;
            defaults to 'median' when no metadata exists. Use None explicitly only
            if the saved model metadata also has manage_nan=None.
        verbose: If True, print prediction information
        
    Returns:
        If return_proba=False: Array of predictions
        If return_proba=True (classification only): Tuple of (predictions, probabilities)
        
    Raises:
        ValueError: If feature names don't match the trained model
        FileNotFoundError: If model files are not found
        
    Example:
        >>> from pharmatoxai.nn_inference import predict_nn_saved
        >>> from pharmatoxai.nn_models import create_mlp_regressor
        >>> predictions = predict_nn_saved(
        ...     'models/my_nn_model',
        ...     X_new,
        ...     model_class=create_mlp_regressor(input_dim=100)
        ... )
        >>> print(f"Predicted values: {predictions[:5]}")
    """
    # Load metadata
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Load model
    loaded = load_nn_model(
        model_path,
        model_class=model_class,
        load_data=True,
        load_scaler=True,
        verbose=False,
    )
    
    model = loaded["model"]
    scaler = loaded.get("scaler", None)
    
    # Validate features
    expected_features = metadata.get("feature_names", [])
    if expected_features:
        if not all(feat in X_new.columns for feat in expected_features):
            missing = [f for f in expected_features if f not in X_new.columns]
            raise ValueError(
                f"Input data missing {len(missing)} required features. "
                f"First few missing: {missing[:5]}"
            )
        
        # Reorder columns to match training data
        X_new = X_new[expected_features]

    preprocessing = _metadata_preprocessing(metadata)
    if manage_nan is None:
        manage_nan = preprocessing.get("manage_nan", "median")
    fill_values = _training_nan_fill_values(loaded, expected_features, manage_nan)
    X_clean, nan_info = handle_nn_feature_nans(
        X_new,
        manage_nan=manage_nan,
        fill_values=fill_values,
        allow_drop=False,
        return_info=True,
    )
    if nan_info["n_missing_values"] and fill_values is None and manage_nan in {"median", "mean", "zero"}:
        fill_values = nan_info.get("fill_values")
        if verbose:
            print(
                "[predict_nn_saved] Warning: no training NaN fill values found; "
                f"using current batch {manage_nan} values."
            )
    
    # Scale if needed
    X_scaled = X_clean
    if scaler is not None:
        X_scaled = scaler.transform(X_clean)
    
    if verbose:
        task_type = metadata.get("task_type", "Unknown")
        model_name = metadata.get("model_name", "Unknown")
        print(f"[predict_nn_saved] Model: {model_name} ({task_type})")
        print(f"[predict_nn_saved] Making predictions for {len(X_new)} samples...")
    
    # Make predictions
    predictions = predict_nn(model, X_scaled, device=device)
    
    if verbose:
        print(f"[predict_nn_saved] Predictions generated: {len(predictions)} samples")
    
    # For classification, optionally return probabilities
    if return_proba:
        task_type = metadata.get("task_type", "")
        if task_type == "classification":
            try:
                probabilities = predict_proba_nn(model, X_scaled, device=device)
                if verbose:
                    print(f"[predict_nn_saved] Class probabilities generated")
                return predictions, probabilities
            except Exception as e:
                if verbose:
                    print(f"[predict_nn_saved] Warning: Could not get probabilities: {e}")
                return predictions, None
        else:
            if verbose:
                print(f"[predict_nn_saved] Warning: return_proba=True but model is not a classifier")
            return predictions, None
    
    return predictions


def batch_predict_nn(
    model_path: str,
    X_list: List[pd.DataFrame],
    model_class: Any = None,
    aggregate: str = "concat",
    device: Optional[str] = None,
    manage_nan: Optional[str] = None,
    verbose: bool = True,
) -> Union[List[np.ndarray], np.ndarray]:
    """
    Make predictions on multiple batches of data using a saved neural network model.
    
    Useful for processing large datasets in chunks or when data comes from
    multiple sources that need separate tracking.
    
    Args:
        model_path: Path to the saved model directory
        X_list: List of feature DataFrames to predict on
        model_class: PyTorch model class instance (required)
        aggregate: How to combine results - 'concat' (single array) or 'separate' (list)
        device: Device to use for prediction ('cuda', 'cpu', or None for auto)
        manage_nan: NaN handling for each batch. If None, reuse training metadata.
        verbose: If True, print progress information
        
    Returns:
        If aggregate='concat': Single array with all predictions concatenated
        If aggregate='separate': List of prediction arrays, one per input DataFrame
        
    Example:
        >>> from pharmatoxai.nn_inference import batch_predict_nn
        >>> batches = [batch1_df, batch2_df, batch3_df]
        >>> all_predictions = batch_predict_nn(
        ...     'models/my_model', batches,
        ...     model_class=model_instance
        ... )
        >>> print(f"Total predictions: {len(all_predictions)}")
    """
    if not X_list:
        raise ValueError("X_list cannot be empty")
    
    if verbose:
        print(f"[batch_predict_nn] Processing {len(X_list)} batches...")
    
    predictions_list = []
    
    for i, X_batch in enumerate(X_list):
        if verbose:
            print(f"[batch_predict_nn] Processing batch {i+1}/{len(X_list)} ({len(X_batch)} samples)...")
        
        batch_predictions = predict_nn_saved(
            model_path=model_path,
            X_new=X_batch,
            model_class=model_class,
            return_proba=False,
            device=device,
            manage_nan=manage_nan,
            verbose=False,
        )
        predictions_list.append(batch_predictions)
    
    if aggregate == "concat":
        combined = np.concatenate(predictions_list)
        if verbose:
            print(f"[batch_predict_nn] Combined predictions: {len(combined)} samples")
        return combined
    elif aggregate == "separate":
        if verbose:
            print(f"[batch_predict_nn] Returning {len(predictions_list)} separate prediction arrays")
        return predictions_list
    else:
        raise ValueError(f"Unknown aggregate method: {aggregate}. Use 'concat' or 'separate'")


def load_and_predict_nn(
    model_path: str,
    model_class: Any,
    data_path: str = None,
    X_new: pd.DataFrame = None,
    target_col: str = None,
    return_proba: bool = False,
    return_metrics: bool = False,
    device: Optional[str] = None,
    manage_nan: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Convenience function to load model and predict, optionally loading data from file.
    
    This is a high-level function that handles common inference workflows:
    - Load data from CSV file or use provided DataFrame
    - Load trained model and scaler
    - Make predictions
    - Calculate metrics if true labels are provided
    
    Args:
        model_path: Path to the saved model directory
        model_class: PyTorch model class instance (required)
        data_path: Path to CSV file with data (optional if X_new provided)
        X_new: Feature DataFrame for prediction (optional if data_path provided)
        target_col: Column name with true labels for metric calculation (optional)
        return_proba: If True and classifier, return class probabilities
        return_metrics: If True and target_col provided, calculate and return metrics
        device: Device to use for prediction ('cuda', 'cpu', or None for auto)
        manage_nan: NaN handling for feature values. If None, reuse training metadata.
        verbose: If True, print progress information
        
    Returns:
        Dictionary containing:
        - 'predictions': Array of predictions
        - 'probabilities': Class probabilities (if return_proba=True and applicable)
        - 'metrics': Performance metrics (if return_metrics=True and target_col provided)
        - 'data': Original data DataFrame
        - 'model_info': Metadata about the loaded model
        
    Example:
        >>> from pharmatoxai.nn_inference import load_and_predict_nn
        >>> result = load_and_predict_nn(
        ...     model_path='models/my_model',
        ...     model_class=model_instance,
        ...     data_path='new_compounds.csv'
        ... )
        >>> predictions = result['predictions']
        >>> print(f"Generated {len(predictions)} predictions")
    """
    # Load metadata
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Load data
    if data_path is not None:
        if verbose:
            print(f"[load_and_predict_nn] Loading data from: {data_path}")
        data = pd.read_csv(data_path)
        if verbose:
            print(f"[load_and_predict_nn] Loaded {len(data)} samples")
    elif X_new is not None:
        data = X_new.copy()
    else:
        raise ValueError("Either data_path or X_new must be provided")
    
    # Extract features
    expected_features = metadata.get("feature_names", [])
    
    if expected_features and all(feat in data.columns for feat in expected_features):
        X_predict = data[expected_features]
    else:
        # Try to use all numeric columns
        X_predict = data.select_dtypes(include=[np.number])
        if verbose:
            print(f"[load_and_predict_nn] Using {len(X_predict.columns)} numeric columns as features")
    
    # Extract true labels if provided
    y_true = None
    if target_col and target_col in data.columns:
        y_true = data[target_col]
        if verbose:
            print(f"[load_and_predict_nn] Found target column: {target_col}")
    
    # Make predictions
    if return_proba:
        predictions, probabilities = predict_nn_saved(
            model_path=model_path,
            X_new=X_predict,
            model_class=model_class,
            return_proba=True,
            device=device,
            manage_nan=manage_nan,
            verbose=verbose,
        )
    else:
        predictions = predict_nn_saved(
            model_path=model_path,
            X_new=X_predict,
            model_class=model_class,
            return_proba=False,
            device=device,
            manage_nan=manage_nan,
            verbose=verbose,
        )
        probabilities = None
    
    result = {
        "predictions": predictions,
        "data": data,
        "model_info": metadata,
    }
    
    if return_proba and probabilities is not None:
        result["probabilities"] = probabilities
    
    # Calculate metrics if target available
    if return_metrics and y_true is not None:
        import sklearn.metrics
        
        task_type = metadata.get("task_type", "")
        metrics = {}
        
        if task_type == "regression":
            metrics["r2"] = float(sklearn.metrics.r2_score(y_true, predictions))
            metrics["rmse"] = float(np.sqrt(sklearn.metrics.mean_squared_error(y_true, predictions)))
            metrics["mae"] = float(sklearn.metrics.mean_absolute_error(y_true, predictions))
            metrics["mape"] = float(sklearn.metrics.mean_absolute_percentage_error(y_true, predictions))
        
        elif task_type == "classification":
            metrics["accuracy"] = float(sklearn.metrics.accuracy_score(y_true, predictions))
            metrics["f1_macro"] = float(sklearn.metrics.f1_score(y_true, predictions, average="macro", zero_division=0))
            metrics["f1_weighted"] = float(sklearn.metrics.f1_score(y_true, predictions, average="weighted", zero_division=0))
            
            # ROC-AUC
            try:
                n_classes = len(np.unique(predictions))
                if n_classes == 2:
                    metrics["roc_auc"] = float(sklearn.metrics.roc_auc_score(y_true, probabilities[:, 1] if probabilities is not None else predictions))
                else:
                    metrics["roc_auc"] = float(sklearn.metrics.roc_auc_score(
                        y_true, probabilities if probabilities is not None else predictions,
                        multi_class="ovr", average="weighted"
                    ))
            except Exception:
                pass
        
        if verbose and metrics:
            print(f"[load_and_predict_nn] Calculated metrics: {', '.join(metrics.keys())}")
        
        result["metrics"] = metrics
    
    return result


def get_model_predictions_with_info(
    model_path: str,
    model_class: Any,
    X_new: pd.DataFrame,
    include_feature_validation: bool = True,
    device: Optional[str] = None,
    manage_nan: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Get predictions along with comprehensive model and validation information.
    
    Combines model loading, feature validation, and prediction in one call.
    
    Args:
        model_path: Path to the saved model directory
        model_class: PyTorch model class instance (required)
        X_new: Feature DataFrame for prediction
        include_feature_validation: If True, validate features and report
        device: Device to use for prediction ('cuda', 'cpu', or None for auto)
        manage_nan: NaN handling for feature values. If None, reuse training metadata.
        verbose: If True, print information
        
    Returns:
        Dictionary with predictions, model info, and validation results
        
    Example:
        >>> result = get_model_predictions_with_info(
        ...     'models/my_model',
        ...     model_class=model_instance,
        ...     X_new=X_new,
        ...     include_feature_validation=True
        ... )
        >>> print(f"Valid: {result['feature_validation']['is_valid']}")
        >>> print(f"Predictions: {result['predictions'][:5]}")
    """
    result = {
        "predictions": None,
        "model_info": None,
        "feature_validation": None,
    }
    
    # Get model info
    model_info = get_nn_model_info(model_path, verbose=verbose)
    result["model_info"] = model_info
    
    # Validate features
    if include_feature_validation:
        validation = validate_nn_model_features(model_path, X_new, verbose=verbose)
        result["feature_validation"] = validation
        
        if not validation["is_valid"]:
            raise ValueError(
                f"Feature validation failed. Missing: {validation['missing_features']}, "
                f"Extra: {validation['extra_features']}"
            )
    
    # Make predictions
    predictions = predict_nn_saved(
        model_path=model_path,
        X_new=X_new,
        model_class=model_class,
        return_proba=False,
        device=device,
        manage_nan=manage_nan,
        verbose=verbose,
    )
    result["predictions"] = predictions
    
    return result
