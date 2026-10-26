"""
Model inference utilities for making predictions with saved QSAR/QSPR models.

This module provides simple functions to load trained models and make predictions
on new molecular data. Supports both regression and classification models.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Union, List, Tuple

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


def _model_feature_names(model: Any) -> list:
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


def _prediction_feature_names(metadata: Dict[str, Any], model: Any = None) -> list:
    model_features = _model_feature_names(model)
    if model_features:
        return model_features
    return (
        metadata.get("input_features_required_by_pipeline")
        or metadata.get("feature_names", [])
    )


def _is_pipeline_like(model: Any) -> bool:
    if hasattr(model, "steps"):
        return True
    best = getattr(model, "best_estimator_", None)
    if best is not None and hasattr(best, "steps"):
        return True
    regressor = getattr(model, "regressor_", None)
    return regressor is not None and hasattr(regressor, "steps")


def _select_expected_features(X_new: pd.DataFrame, expected_features: list) -> pd.DataFrame:
    if expected_features:
        if not all(feat in X_new.columns for feat in expected_features):
            missing = [f for f in expected_features if f not in X_new.columns]
            raise ValueError(
                f"Input data missing {len(missing)} required features. "
                f"First few missing: {missing[:5]}"
            )
        return X_new[expected_features]
    return X_new


def _apply_saved_scaler_if_needed(
    model_path: str,
    metadata: Dict[str, Any],
    model: Any,
    X_new: pd.DataFrame,
):
    if _is_pipeline_like(model) or not metadata.get("has_scaler"):
        return X_new

    scaler_path = os.path.join(model_path, "scaler.pkl")
    if not os.path.exists(scaler_path):
        return X_new

    scaler = joblib.load(scaler_path)
    X_scaled = scaler.transform(X_new)
    return pd.DataFrame(X_scaled, columns=X_new.columns, index=X_new.index)


def _decode_predictions_if_possible(model: Any, predictions):
    label_encoder = getattr(model, "label_encoder", None)
    if label_encoder is None:
        return predictions
    try:
        return label_encoder.inverse_transform(np.asarray(predictions, dtype=int))
    except Exception:
        return predictions


def predict(
    model_path: str,
    X_new: pd.DataFrame,
    return_proba: bool = True,
    keep_original_columns: bool = False,
    verbose: bool = True,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Make predictions using a saved model on new data.
    
    This function loads a saved model and makes predictions on new feature data.
    For classification models, can optionally return class probabilities.
    Automatically validates that input features match the trained model.
    
    Args:
        model_path: Path to the saved model directory
        X_new: Feature matrix for prediction (pandas DataFrame)
        return_proba: If True and model is classifier, return class probabilities
        keep_original_columns: If True, return predictions with original DataFrame columns
        verbose: If True, print prediction information
        
    Returns:
        If return_proba=False: Array of predictions
        If return_proba=True (classification only): Tuple of (predictions, probabilities)
        
    Raises:
        ValueError: If feature names don't match the trained model
        FileNotFoundError: If model files are not found
        
    Example:
        >>> # Regression
        >>> predictions = predict('models/my_qsar_model', X_new)
        >>> print(f"Predicted values: {predictions[:5]}")
        
        >>> # Classification with probabilities
        >>> y_pred, y_proba = predict(
        ...     'models/toxicity_classifier',
        ...     X_new,
        ...     return_proba=True
        ... )
        >>> print(f"Predictions: {y_pred[:5]}")
        >>> print(f"Probabilities: {y_proba[:5]}")
    """
    # Load metadata to get model info
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Load model
    model_file = os.path.join(model_path, "model.pkl")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found at: {model_file}")
    
    model = joblib.load(model_file)
    
    expected_features = _prediction_feature_names(metadata, model)
    X_new = _select_expected_features(X_new, expected_features)
    X_new = _apply_saved_scaler_if_needed(model_path, metadata, model, X_new)
    
    if verbose:
        task_type = metadata.get("task_type", "Unknown")
        model_name = metadata.get("model_name", "Unknown")
        print(f"[predict] Model: {model_name} ({task_type})")
        print(f"[predict] Making predictions for {len(X_new)} samples...")
    
    # Make predictions
    predictions = model.predict(X_new)
    if metadata.get("task_type") == "classification":
        predictions = _decode_predictions_if_possible(model, predictions)
    
    if verbose:
        print(f"[predict] Predictions generated: {len(predictions)} samples")
    
    # For classification, optionally return probabilities
    if return_proba:
        task_type = metadata.get("task_type", "")
        if task_type == "classification" or hasattr(model, "predict_proba"):
            try:
                probabilities = model.predict_proba(X_new)
                if verbose:
                    print(f"[predict] Class probabilities generated")
                return predictions, probabilities
            except (AttributeError, NotImplementedError):
                if verbose:
                    print(f"[predict] Warning: Model does not support probability predictions")
                return predictions, None
        else:
            if verbose:
                print(f"[predict] Warning: return_proba=True but model is not a classifier")
            return predictions, None
    
    return predictions


def batch_predict(
    model_path: str,
    X_list: List[pd.DataFrame],
    aggregate: str = "concat",
    verbose: bool = True,
) -> Union[List[np.ndarray], np.ndarray]:
    """
    Make predictions on multiple batches of data using a saved model.
    
    Useful for processing large datasets in chunks or when data comes from
    multiple sources that need separate tracking.
    
    Args:
        model_path: Path to the saved model directory
        X_list: List of feature DataFrames to predict on
        aggregate: How to combine results - 'concat' (single array) or 'separate' (list)
        verbose: If True, print progress information
        
    Returns:
        If aggregate='concat': Single array with all predictions concatenated
        If aggregate='separate': List of prediction arrays, one per input DataFrame
        
    Example:
        >>> # Process multiple data batches
        >>> batches = [batch1_df, batch2_df, batch3_df]
        >>> all_predictions = batch_predict('models/my_model', batches)
        >>> print(f"Total predictions: {len(all_predictions)}")
        
        >>> # Keep predictions separate per batch
        >>> predictions_list = batch_predict(
        ...     'models/my_model',
        ...     batches,
        ...     aggregate='separate'
        ... )
        >>> for i, preds in enumerate(predictions_list):
     from pathlib import Path
    if (Path(model_path) / "gnn_config.json").is_file():
        from pharmatoxai.gnn_models import GraphQSARRegressor
        model = GraphQSARRegressor.load(model_path)
        outputs = [model.predict(frame) for frame in X_list]
        if aggregate == "separate":
            return outputs
        if aggregate == "concat":
            return np.concatenate(outputs) if outputs else np.array([])
        raise ValueError("aggregate must be concat or separate")
       ...     print(f"Batch {i}: {len(preds)} predictions")
    """
    if not X_list:
        raise ValueError("X_list cannot be empty")
    
    if verbose:
        print(f"[batch_predict] Processing {len(X_list)} batches...")
    
    predictions_list = []
    
    for i, X_batch in enumerate(X_list):
        if verbose:
            print(f"[batch_predict] Processing batch {i+1}/{len(X_list)} ({len(X_batch)} samples)...")
        
        batch_predictions = predict(
            model_path=model_path,
            X_new=X_batch,
            return_proba=False,
            verbose=False,
        )
        predictions_list.append(batch_predictions)
    
    if aggregate == "concat":
        combined = np.concatenate(predictions_list)
        if verbose:
            print(f"[batch_predict] Combined predictions: {len(combined)} samples")
        return combined
    elif aggregate == "separate":
        if verbose:
            print(f"[batch_predict] Returning {len(predictions_list)} separate prediction arrays")
        return predictions_list
    else:
        raise ValueError(f"Unknown aggregate method: {aggregate}. Use 'concat' or 'separate'")


def load_and_predict(
    model_path: str,
    data_path: str = None,
    X_new: pd.DataFrame = None,
    smiles_col: str = None,
    target_col: str = None,
    return_proba: bool = False,
    return_metrics: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Convenience function to load model and predict, optionally loading data from file.
    
    This is a high-level function that handles common inference workflows:
    - Load data from CSV file or use provided DataFrame
    - Extract SMILES if needed for featurization
    - Make predictions
    - Calculate metrics if true labels are provided
    
    Args:
        model_path: Path to the saved model directory
        data_path: Path to CSV file with data (optional if X_new provided)
        X_new: Feature DataFrame for prediction (optional if data_path provided)
        smiles_col: Column name with SMILES strings (optional)
        target_col: Column name with true labels for metric calculation (optional)
        return_proba: If True and classifier, return class probabilities
        return_metrics: If True and target_col provided, calculate and return metrics
        verbose: If True, print progress information
        
    Returns:
        Dictionary containing:
        - 'predictions': Array of predictions
        - 'probabilities': Class probabilities (if return_proba=True and applicable)
        - 'metrics': Performance metrics (if return_metrics=True and target_col provided)
        - 'data': Original data DataFrame
        - 'model_info': Metadata about the loaded model
        
    Example:
        >>> # Predict from CSV file
        >>> result = load_and_predict(
        ...     model_path='models/my_model',
        ...     data_path='new_compounds.csv'
        ... )
        >>> predictions = result['predictions']
        
        >>> # Predict and evaluate
        >>> result = load_and_predict(
        ...     model_path='models/toxicity_model',
        ...     data_path='test_set.csv',
        ...     target_col='toxicity',
        ...     return_proba=True,
        ...     return_metrics=True
        ... )
        >>> print(f"Accuracy: {result['metrics']['accuracy']:.4f}")
    """
    # Load metadata
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Load data if path provided
    if data_path is not None:
        if verbose:
            print(f"[load_and_predict] Loading data from: {data_path}")
        data = pd.read_csv(data_path)
        if verbose:
            print(f"[load_and_predict] Loaded {len(data)} samples")
    elif X_new is not None:
        data = X_new.copy()
    else:
        raise ValueError("Either data_path or X_new must be provided")
    
    # Extract features (assuming features are already in the data)
    # If SMILES column is provided, user should featurize separately
    model = None
    model_file = os.path.join(model_path, "model.pkl")
    if os.path.exists(model_file):
        model = joblib.load(model_file)

    expected_features = _prediction_feature_names(metadata, model)
    
    if expected_features and all(feat in data.columns for feat in expected_features):
        X_predict = data[expected_features]
    else:
        # Try to use all numeric columns
        X_predict = data.select_dtypes(include=[np.number])
        if verbose:
            print(f"[load_and_predict] Using {len(X_predict.columns)} numeric columns as features")
    
    # Extract true labels if provided
    y_true = None
    if target_col and target_col in data.columns:
        y_true = data[target_col]
        if verbose:
            print(f"[load_and_predict] Found target column: {target_col}")
    
    # Make predictions
    if return_proba:
        predictions, probabilities = predict(
            model_path=model_path,
            X_new=X_predict,
            return_proba=True,
            verbose=verbose,
        )
    else:
        predictions = predict(
            model_path=model_path,
            X_new=X_predict,
            return_proba=False,
            verbose=verbose,
        )
        probabilities = None
    
    # Build result dictionary
    result = {
        "predictions": predictions,
        "data": data,
        "model_info": {
            "model_name": metadata.get("model_name"),
            "task_type": metadata.get("task_type"),
            "model_type": metadata.get("model_type"),
            "n_features": metadata.get("n_features"),
        },
    }
    
    if probabilities is not None:
        result["probabilities"] = probabilities
    
    # Calculate metrics if requested and labels available
    if return_metrics and y_true is not None:
        metrics = _calculate_metrics(
            y_true=y_true,
            y_pred=predictions,
            task_type=metadata.get("task_type"),
            y_proba=probabilities,
        )
        result["metrics"] = metrics
        
        if verbose:
            print(f"\n[load_and_predict] Metrics:")
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {metric_name}: {value:.4f}")
                else:
                    print(f"  {metric_name}: {value}")
    
    return result


def predict_with_uncertainty(
    model_path: str,
    X_new: pd.DataFrame,
    n_estimators: int = None,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Make predictions with uncertainty estimation for ensemble models.
    
    For tree-based ensemble models (RandomForest, GradientBoosting, etc.),
    this function provides uncertainty estimates by analyzing prediction
    variance across individual trees in the ensemble.
    
    Args:
        model_path: Path to the saved model directory
        X_new: Feature matrix for prediction
        n_estimators: Number of trees to use (None = all trees)
        verbose: If True, print information
        
    Returns:
        Dictionary containing:
        - 'predictions': Mean predictions across trees
        - 'std': Standard deviation of predictions across trees
        - 'lower_bound': Lower bound of 95% confidence interval
        - 'upper_bound': Upper bound of 95% confidence interval
        
    Raises:
        ValueError: If model doesn't support tree-based predictions
        
    Example:
        >>> result = predict_with_uncertainty('models/rf_model', X_new)
        >>> y_pred = result['predictions']
        >>> y_std = result['std']
        >>> print(f"Prediction: {y_pred[0]:.2f} ± {y_std[0]:.2f}")
    """
    # Load model
    model_file = os.path.join(model_path, "model.pkl")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found at: {model_file}")
    
    model = joblib.load(model_file)
    
    # Check if model supports tree-based predictions
    supported_types = ["RandomForestRegressor", "RandomForestClassifier", 
                      "ExtraTreesRegressor", "ExtraTreesClassifier"]
    
    model_type = type(model).__name__
    
    # Handle wrapped models or pipelines
    if hasattr(model, "best_estimator_"):
        actual_model = model.best_estimator_
    elif hasattr(model, "regressor"):
        actual_model = model.regressor
    elif hasattr(model, "steps"):
        actual_model = model.steps[-1][1]
    else:
        actual_model = model
    
    actual_model_type = type(actual_model).__name__
    
    if actual_model_type not in supported_types:
        raise ValueError(
            f"Model type {actual_model_type} does not support uncertainty estimation. "
            f"Supported types: {supported_types}"
        )
    
    if verbose:
        print(f"[predict_with_uncertainty] Model: {actual_model_type}")
        print(f"[predict_with_uncertainty] Using {actual_model.n_estimators} trees")
    
    # Get predictions from individual trees
    tree_predictions = []
    
    if hasattr(actual_model, "estimators_"):
        for tree in actual_model.estimators_[:n_estimators]:
            pred = tree.predict(X_new)
            tree_predictions.append(pred)
    else:
        raise ValueError("Model does not have accessible individual estimators")
    
    # Convert to array: shape (n_trees, n_samples)
    tree_predictions = np.array(tree_predictions)
    
    # Calculate statistics
    mean_pred = np.mean(tree_predictions, axis=0)
    std_pred = np.std(tree_predictions, axis=0)
    
    # 95% confidence interval (assuming normal distribution)
    lower_bound = mean_pred - 1.96 * std_pred
    upper_bound = mean_pred + 1.96 * std_pred
    
    if verbose:
        print(f"[predict_with_uncertainty] Predictions generated for {len(X_new)} samples")
        print(f"[predict_with_uncertainty] Mean std: {np.mean(std_pred):.4f}")
    
    return {
        "predictions": mean_pred,
        "std": std_pred,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
    }


def _calculate_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    task_type: str,
    y_proba: np.ndarray = None,
) -> Dict[str, float]:
    """
    Calculate appropriate metrics based on task type.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        task_type: 'regression' or 'classification'
        y_proba: Class probabilities (for classification)
        
    Returns:
        Dictionary of metric names and values
    """
    from sklearn.metrics import (
        r2_score,
        f1_score,
        recall_score,
        roc_auc_score,
        accuracy_score,
        precision_score,
        mean_squared_error,
        mean_absolute_error,
    )
    
    metrics = {}
    
    if task_type == "regression":
        metrics["r2"] = r2_score(y_true, y_pred)
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        
    elif task_type == "classification":
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        
        # Handle multiclass vs binary
        n_classes = len(np.unique(y_true))
        
        if n_classes == 2:
            metrics["precision"] = precision_score(y_true, y_pred)
            metrics["recall"] = recall_score(y_true, y_pred)
            metrics["f1"] = f1_score(y_true, y_pred)
            
            if y_proba is not None:
                # For binary classification, use probabilities of positive class
                if y_proba.ndim == 2 and y_proba.shape[1] == 2:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        else:
            # Multiclass
            metrics["precision"] = precision_score(y_true, y_pred, average="weighted")
            metrics["recall"] = recall_score(y_true, y_pred, average="weighted")
            metrics["f1"] = f1_score(y_true, y_pred, average="weighted")
            
            if y_proba is not None:
                try:
                    metrics["roc_auc"] = roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="weighted"
                    )
                except ValueError:
                    # ROC AUC may fail for some multiclass scenarios
                    pass
    
    return metrics


def get_model_info(model_path: str, verbose: bool = True) -> Dict[str, Any]:
    """
    Get information about a saved model without loading it.
    
    This function reads the model metadata to provide information about
    the model type, training data, features, and other details without
    loading the actual model object into memory.
    
    Args:
        model_path: Path to the saved model directory
        verbose: If True, print model information
        
    Returns:
        Dictionary with model metadata
        
    Example:
        >>> info = get_model_info('models/my_qsar_model')
        >>> print(f"Model type: {info['model_type']}")
        >>> print(f"Features: {info['n_features']}")
        >>> print(f"Task: {info['task_type']}")
    """
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    if verbose:
        print(f"Model: {metadata.get('model_name', 'Unknown')}")
        print(f"Task type: {metadata.get('task_type', 'Unknown')}")
        print(f"Model type: {metadata.get('model_type', 'Unknown')}")
        print(f"Features: {metadata.get('n_features', 'Unknown')}")
        print(f"Training samples: {metadata.get('n_train_samples', 'Unknown')}")
        print(f"Test samples: {metadata.get('n_test_samples', 'Unknown')}")
        print(f"Saved on: {metadata.get('timestamp', 'Unknown')}")
        
        if metadata.get("has_scaler"):
            print(f"Has scaler: Yes")
        if metadata.get("has_ad_info"):
            print(f"Has applicability domain info: Yes")
    
    return metadata


def validate_features(
    model_path: str,
    X_new: pd.DataFrame,
    raise_error: bool = False,
) -> Dict[str, Any]:
    """
    Validate that input features match the trained model.
    
    Checks for missing features, extra features, and feature order.
    
    Args:
        model_path: Path to the saved model directory
        X_new: Feature DataFrame to validate
        raise_error: If True, raise ValueError on validation failure
        
    Returns:
        Dictionary with validation results:
        - 'valid': Boolean indicating if features are valid
        - 'missing_features': List of features missing from X_new
        - 'extra_features': List of features in X_new not in model
        - 'message': Validation message
        
    Example:
        >>> validation = validate_features('models/my_model', X_new)
        >>> if not validation['valid']:
        ...     print(f"Warning: {validation['message']}")
        ...     print(f"Missing: {validation['missing_features']}")
    """
    # Load metadata
    meta_path = os.path.join(model_path, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    model = None
    model_file = os.path.join(model_path, "model.pkl")
    if os.path.exists(model_file):
        model = joblib.load(model_file)

    expected_features = _prediction_feature_names(metadata, model)
    
    if not expected_features:
        return {
            "valid": True,
            "missing_features": [],
            "extra_features": [],
            "message": "No feature names stored in model metadata"
        }
    
    input_features = X_new.columns.tolist()
    
    missing = [f for f in expected_features if f not in input_features]
    extra = [f for f in input_features if f not in expected_features]
    
    valid = len(missing) == 0
    
    if valid:
        message = "All required features present"
    else:
        message = f"Missing {len(missing)} required features"
    
    if extra:
        message += f", {len(extra)} extra features (will be ignored)"
    
    result = {
        "valid": valid,
        "missing_features": missing,
        "extra_features": extra,
        "message": message,
    }
    
    if raise_error and not valid:
        raise ValueError(
            f"Feature validation failed: {message}\n"
            f"Missing features: {missing[:10]}"
        )
    
    return result


# ============================================================
# Ensemble Inference Functions
# ============================================================


def load_ensemble_models(
    model_paths: List[str],
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load multiple models to create an ensemble for inference.
    
    This function loads several trained models and validates that they are
    compatible for ensemble predictions (same task type, same features).
    
    Args:
        model_paths: List of paths to saved model directories
        verbose: If True, print loading information
        
    Returns:
        Dictionary containing:
        - 'models': List of loaded model objects
        - 'model_names': List of model names
        - 'model_paths': List of model paths
        - 'n_models': Number of models in ensemble
        - 'task_type': Task type (regression/classification)
        - 'feature_names': Expected feature names
        - 'metadata': List of metadata dicts for each model
        
    Raises:
        ValueError: If models are incompatible (different task types or features)
        
    Example:
        >>> model_paths = [
        ...     'models/rf_model',
        ...     'models/xgb_model',
        ...     'models/lgbm_model'
        ... ]
        >>> ensemble = load_ensemble_models(model_paths)
        >>> print(f"Loaded {ensemble['n_models']} models")
    """
    if not model_paths:
        raise ValueError("model_paths cannot be empty")
    
    if verbose:
        print(f"[load_ensemble_models] Loading {len(model_paths)} models...")
    
    models = []
    model_names = []
    metadata_list = []
    
    # Load first model to get reference features and task type
    meta_path_0 = os.path.join(model_paths[0], "metadata.json")
    if not os.path.exists(meta_path_0):
        raise FileNotFoundError(f"Metadata not found: {meta_path_0}")
    
    with open(meta_path_0, "r") as f:
        ref_metadata = json.load(f)
    
    ref_task_type = ref_metadata.get("task_type")
    ref_features = _prediction_feature_names(ref_metadata)
    
    # Load all models and validate compatibility
    for i, model_path in enumerate(model_paths):
        # Load metadata
        meta_path = os.path.join(model_path, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata not found: {meta_path}")
        
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        # Validate task type
        task_type = metadata.get("task_type")
        if task_type != ref_task_type:
            raise ValueError(
                f"Incompatible task types: model 0 is {ref_task_type}, "
                f"model {i} is {task_type}"
            )
        
        # Validate features
        features = _prediction_feature_names(metadata)
        if features and ref_features and features != ref_features:
            raise ValueError(
                f"Incompatible features: model 0 has {len(ref_features)} features, "
                f"model {i} has {len(features)} features"
            )
        
        # Load model
        model_file = os.path.join(model_path, "model.pkl")
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        model = joblib.load(model_file)
        models.append(model)
        model_names.append(metadata.get("model_name", f"model_{i}"))
        metadata_list.append(metadata)
        
        if verbose:
            print(f"[load_ensemble_models]   ✅ Loaded: {metadata.get('model_name')} "
                  f"({metadata.get('model_type')})")
    
    ensemble = {
        "models": models,
        "model_names": model_names,
        "model_paths": model_paths,
        "n_models": len(models),
        "task_type": ref_task_type,
        "feature_names": ref_features,
        "metadata": metadata_list,
    }
    
    if verbose:
        print(f"[load_ensemble_models] ✅ Ensemble created with {len(models)} models")
        print(f"[load_ensemble_models]    Task type: {ref_task_type}")
        print(f"[load_ensemble_models]    Features: {len(ref_features)}")
    
    return ensemble


def predict_ensemble(
    ensemble: Dict[str, Any],
    X_new: pd.DataFrame,
    aggregation: str = "mean",
    return_individual: bool = False,
    return_uncertainty: bool = True,
    confidence_level: float = 0.95,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Make predictions using an ensemble of models with uncertainty estimation.
    
    This function generates predictions from each model in the ensemble and
    combines them using the specified aggregation method. It also provides
    uncertainty estimates based on the variance across models.
    
    Args:
        ensemble: Ensemble dictionary from load_ensemble_models()
        X_new: Feature matrix for prediction
        aggregation: Aggregation method ('mean', 'median', 'weighted_mean')
        return_individual: If True, return predictions from each model
        return_uncertainty: If True, compute uncertainty metrics
        confidence_level: Confidence level for prediction intervals (default: 0.95)
        verbose: If True, print progress information
        
    Returns:
        Dictionary containing:
        - 'predictions': Aggregated predictions
        - 'std': Standard deviation across models (if return_uncertainty=True)
        - 'lower_bound': Lower bound of confidence interval (if return_uncertainty=True)
        - 'upper_bound': Upper bound of confidence interval (if return_uncertainty=True)
        - 'individual_predictions': Dict with predictions per model (if return_individual=True)
        - 'model_agreement': Agreement score between models (if return_uncertainty=True)
        
    Example:
        >>> ensemble = load_ensemble_models(['models/m1', 'models/m2', 'models/m3'])
        >>> result = predict_ensemble(ensemble, X_new)
        >>> predictions = result['predictions']
        >>> uncertainty = result['std']
        >>> print(f"Prediction: {predictions[0]:.2f} ± {uncertainty[0]:.2f}")
    """
    if "models" not in ensemble:
        raise ValueError("Invalid ensemble dict. Use load_ensemble_models() first.")
    
    models = ensemble["models"]
    model_names = ensemble["model_names"]
    feature_names = ensemble.get("feature_names", [])
    
    # Validate and reorder features if needed
    if feature_names:
        if not all(feat in X_new.columns for feat in feature_names):
            missing = [f for f in feature_names if f not in X_new.columns]
            raise ValueError(f"Missing features: {missing[:5]}")
        X_new = X_new[feature_names]
    
    if verbose:
        print(f"[predict_ensemble] Making predictions with {len(models)} models...")
    
    # Collect predictions from each model
    individual_predictions = {}
    predictions_array = []
    
    for i, (model, name) in enumerate(zip(models, model_names)):
        try:
            y_pred = model.predict(X_new)
            individual_predictions[name] = y_pred
            predictions_array.append(y_pred)
            
            if verbose:
                pred_mean = np.mean(y_pred)
                pred_std = np.std(y_pred)
                print(f"[predict_ensemble]   {name}: mean={pred_mean:.4f}, std={pred_std:.4f}")
        except Exception as e:
            if verbose:
                print(f"[predict_ensemble]   ⚠️  Error with {name}: {str(e)}")
            continue
    
    if not predictions_array:
        raise ValueError("No successful predictions from any model in ensemble")
    
    # Convert to array: shape (n_models, n_samples)
    predictions_array = np.array(predictions_array)
    
    # Aggregate predictions
    if aggregation == "mean":
        final_predictions = np.mean(predictions_array, axis=0)
    elif aggregation == "median":
        final_predictions = np.median(predictions_array, axis=0)
    elif aggregation == "weighted_mean":
        # Simple weighting by inverse variance (more confident models get more weight)
        variances = np.var(predictions_array, axis=1)
        weights = 1.0 / (variances + 1e-10)
        weights = weights / np.sum(weights)
        final_predictions = np.average(predictions_array, axis=0, weights=weights)
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    
    result = {"predictions": final_predictions}
    
    # Return individual predictions if requested
    if return_individual:
        result["individual_predictions"] = individual_predictions
    
    # Calculate uncertainty metrics
    if return_uncertainty:
        # Standard deviation across models
        std_predictions = np.std(predictions_array, axis=0)
        
        # Confidence interval using normal approximation
        from scipy.stats import norm
        z_score = norm.ppf((1 + confidence_level) / 2)
        margin = z_score * std_predictions
        
        lower_bound = final_predictions - margin
        upper_bound = final_predictions + margin
        
        # Model agreement: coefficient of variation (lower = better agreement)
        # CV = std / |mean|, handle zero means
        cv = np.where(
            np.abs(final_predictions) > 1e-10,
            std_predictions / np.abs(final_predictions),
            std_predictions
        )
        
        result["std"] = std_predictions
        result["lower_bound"] = lower_bound
        result["upper_bound"] = upper_bound
        result["coefficient_of_variation"] = cv
        result["model_agreement"] = 1.0 / (1.0 + cv)  # 0-1 scale, higher = better
        
        if verbose:
            print(f"\n[predict_ensemble] Uncertainty metrics:")
            print(f"   Mean std: {np.mean(std_predictions):.4f}")
            print(f"   Mean agreement: {np.mean(result['model_agreement']):.4f}")
    
    if verbose:
        print(f"\n[predict_ensemble] ✅ Predictions generated for {len(X_new)} samples")
        print(f"   Aggregation: {aggregation}")
        print(f"   Mean prediction: {np.mean(final_predictions):.4f}")
    
    return result


def predict_ensemble_classification(
    ensemble: Dict[str, Any],
    X_new: pd.DataFrame,
    return_proba: bool = True,
    return_individual: bool = False,
    voting: str = "soft",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Make classification predictions using an ensemble with probability voting.
    
    For classification ensembles, this function can use soft voting (average
    probabilities) or hard voting (majority vote) to combine predictions.
    
    Args:
        ensemble: Ensemble dictionary from load_ensemble_models()
        X_new: Feature matrix for prediction
        return_proba: If True, return class probabilities
        return_individual: If True, return predictions from each model
        voting: Voting method - 'soft' (probability averaging) or 'hard' (majority vote)
        verbose: If True, print progress information
        
    Returns:
        Dictionary containing:
        - 'predictions': Final class predictions
        - 'probabilities': Aggregated class probabilities (if return_proba=True)
        - 'prediction_entropy': Entropy of probability distribution (uncertainty)
        - 'individual_predictions': Predictions per model (if return_individual=True)
        - 'vote_counts': Vote counts per class for each sample
        
    Example:
        >>> ensemble = load_ensemble_models(['models/clf1', 'models/clf2'])
        >>> result = predict_ensemble_classification(ensemble, X_new)
        >>> predictions = result['predictions']
        >>> probabilities = result['probabilities']
        >>> entropy = result['prediction_entropy']  # Higher = more uncertain
    """
    if "models" not in ensemble:
        raise ValueError("Invalid ensemble dict. Use load_ensemble_models() first.")
    
    if ensemble["task_type"] != "classification":
        raise ValueError(
            f"This function is for classification only. "
            f"Task type is: {ensemble['task_type']}"
        )
    
    models = ensemble["models"]
    model_names = ensemble["model_names"]
    feature_names = ensemble.get("feature_names", [])
    
    # Validate features
    if feature_names:
        if not all(feat in X_new.columns for feat in feature_names):
            missing = [f for f in feature_names if f not in X_new.columns]
            raise ValueError(f"Missing features: {missing[:5]}")
        X_new = X_new[feature_names]
    
    if verbose:
        print(f"[predict_ensemble_classification] Voting: {voting}")
        print(f"[predict_ensemble_classification] Processing {len(models)} models...")
    
    individual_predictions = {}
    individual_probabilities = {}
    
    all_predictions = []
    all_probabilities = []
    
    for model, name in zip(models, model_names):
        try:
            y_pred = model.predict(X_new)
            individual_predictions[name] = y_pred
            all_predictions.append(y_pred)
            
            if voting == "soft" or return_proba:
                if hasattr(model, "predict_proba"):
                    y_proba = model.predict_proba(X_new)
                    individual_probabilities[name] = y_proba
                    all_probabilities.append(y_proba)
                else:
                    if verbose:
                        print(f"[predict_ensemble_classification] ⚠️  {name} doesn't support predict_proba")
        except Exception as e:
            if verbose:
                print(f"[predict_ensemble_classification] ⚠️  Error with {name}: {str(e)}")
            continue
    
    if not all_predictions:
        raise ValueError("No successful predictions from any model")
    
    all_predictions = np.array(all_predictions)  # shape: (n_models, n_samples)
    
    result = {}
    
    # Soft voting: average probabilities
    if voting == "soft" and all_probabilities:
        all_probabilities = np.array(all_probabilities)  # shape: (n_models, n_samples, n_classes)
        mean_probabilities = np.mean(all_probabilities, axis=0)
        final_predictions = np.argmax(mean_probabilities, axis=1)
        
        result["predictions"] = final_predictions
        result["probabilities"] = mean_probabilities
        
        # Calculate prediction entropy (uncertainty measure)
        # Higher entropy = more uncertain
        from scipy.stats import entropy
        prediction_entropy = np.array([
            entropy(mean_probabilities[i]) for i in range(len(mean_probabilities))
        ])
        result["prediction_entropy"] = prediction_entropy
        
    # Hard voting: majority vote
    elif voting == "hard":
        from scipy.stats import mode
        final_predictions, vote_counts = mode(all_predictions, axis=0, keepdims=False)
        
        result["predictions"] = final_predictions
        result["vote_counts"] = vote_counts
        
        # For hard voting, agreement = vote_count / n_models
        result["vote_agreement"] = vote_counts / len(models)
    
    else:
        raise ValueError("Soft voting requires models with predict_proba support")
    
    # Return individual predictions if requested
    if return_individual:
        result["individual_predictions"] = individual_predictions
        if individual_probabilities:
            result["individual_probabilities"] = individual_probabilities
    
    if verbose:
        print(f"[predict_ensemble_classification] ✅ Predictions generated")
        if "prediction_entropy" in result:
            print(f"   Mean entropy: {np.mean(result['prediction_entropy']):.4f}")
        if "vote_agreement" in result:
            print(f"   Mean agreement: {np.mean(result['vote_agreement']):.4f}")
    
    return result


def evaluate_ensemble(
    ensemble: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate ensemble performance on test data.
    
    Compares ensemble predictions against individual model predictions
    and provides comprehensive metrics.
    
    Args:
        ensemble: Ensemble dictionary from load_ensemble_models()
        X_test: Test feature matrix
        y_test: True test labels
        verbose: If True, print evaluation results
        
    Returns:
        Dictionary containing:
        - 'ensemble_metrics': Metrics for ensemble predictions
        - 'individual_metrics': Metrics for each model
        - 'improvement': How much ensemble improves over best individual model
        
    Example:
        >>> ensemble = load_ensemble_models(model_paths)
        >>> results = evaluate_ensemble(ensemble, X_test, y_test)
        >>> print(f"Ensemble R²: {results['ensemble_metrics']['r2']:.4f}")
        >>> print(f"Improvement: {results['improvement']['r2']:.4f}")
    """
    task_type = ensemble.get("task_type")
    
    # Get ensemble predictions
    if task_type == "regression":
        ensemble_result = predict_ensemble(
            ensemble, X_test, verbose=False, return_individual=True
        )
        ensemble_preds = ensemble_result["predictions"]
        
        # Calculate ensemble metrics
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        ensemble_metrics = {
            "r2": r2_score(y_test, ensemble_preds),
            "rmse": np.sqrt(mean_squared_error(y_test, ensemble_preds)),
            "mae": mean_absolute_error(y_test, ensemble_preds),
        }
        
    elif task_type == "classification":
        ensemble_result = predict_ensemble_classification(
            ensemble, X_test, verbose=False, return_individual=True
        )
        ensemble_preds = ensemble_result["predictions"]
        
        # Calculate ensemble metrics
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
        )
        
        n_classes = len(np.unique(y_test))
        avg = "binary" if n_classes == 2 else "weighted"
        
        ensemble_metrics = {
            "accuracy": accuracy_score(y_test, ensemble_preds),
            "precision": precision_score(y_test, ensemble_preds, average=avg, zero_division=0),
            "recall": recall_score(y_test, ensemble_preds, average=avg, zero_division=0),
            "f1": f1_score(y_test, ensemble_preds, average=avg, zero_division=0),
        }
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    # Calculate individual model metrics
    individual_metrics = {}
    individual_preds = ensemble_result.get("individual_predictions", {})
    
    for name, preds in individual_preds.items():
        if task_type == "regression":
            from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
            individual_metrics[name] = {
                "r2": r2_score(y_test, preds),
                "rmse": np.sqrt(mean_squared_error(y_test, preds)),
                "mae": mean_absolute_error(y_test, preds),
            }
        else:
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
            )
            individual_metrics[name] = {
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds, average=avg, zero_division=0),
                "recall": recall_score(y_test, preds, average=avg, zero_division=0),
                "f1": f1_score(y_test, preds, average=avg, zero_division=0),
            }
    
    # Calculate improvement over best individual model
    improvement = {}
    for metric in ensemble_metrics.keys():
        individual_values = [m[metric] for m in individual_metrics.values()]
        
        if metric == "rmse" or metric == "mae":
            best_individual = min(individual_values)
            improvement[metric] = best_individual - ensemble_metrics[metric]
        else:
            best_individual = max(individual_values)
            improvement[metric] = ensemble_metrics[metric] - best_individual
    
    if verbose:
        print("\n" + "=" * 70)
        print("ENSEMBLE EVALUATION")
        print("=" * 70)
        
        print("\nEnsemble Metrics:")
        for metric, value in ensemble_metrics.items():
            print(f"  {metric.upper()}: {value:.4f}")
        
        print("\nIndividual Model Metrics:")
        for name, metrics in individual_metrics.items():
            print(f"\n  {name}:")
            for metric, value in metrics.items():
                print(f"    {metric}: {value:.4f}")
        
        print("\nImprovement over best individual model:")
        for metric, value in improvement.items():
            sign = "+" if value > 0 else ""
            print(f"  {metric.upper()}: {sign}{value:.4f}")
    
    return {
        "ensemble_metrics": ensemble_metrics,
        "individual_metrics": individual_metrics,
        "improvement": improvement,
    }


def load_and_predict_ensemble(
    model_paths: List[str],
    data_path: str = None,
    X_new: pd.DataFrame = None,
    target_col: str = None,
    aggregation: str = "mean",
    return_uncertainty: bool = True,
    return_metrics: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Convenience function to load ensemble and make predictions in one step.
    
    This high-level function combines ensemble loading and prediction,
    similar to load_and_predict but for multiple models.
    
    Args:
        model_paths: List of paths to saved model directories
        data_path: Path to CSV file with data (optional if X_new provided)
        X_new: Feature DataFrame for prediction (optional if data_path provided)
        target_col: Column name with true labels for metric calculation (optional)
        aggregation: Aggregation method for predictions
        return_uncertainty: If True, return uncertainty estimates
        return_metrics: If True and target_col provided, calculate metrics
        verbose: If True, print progress
        
    Returns:
        Dictionary with ensemble predictions, uncertainty, and optional metrics
        
    Example:
        >>> result = load_and_predict_ensemble(
        ...     model_paths=['models/m1', 'models/m2', 'models/m3'],
        ...     data_path='new_data.csv',
        ...     return_uncertainty=True
        ... )
        >>> predictions = result['predictions']
        >>> uncertainty = result['std']
    """
    # Load ensemble
    if verbose:
        print("[load_and_predict_ensemble] Loading ensemble...")
    
    ensemble = load_ensemble_models(model_paths, verbose=verbose)
    
    # Load data
    if data_path is not None:
        if verbose:
            print(f"[load_and_predict_ensemble] Loading data from: {data_path}")
        data = pd.read_csv(data_path)
    elif X_new is not None:
        data = X_new.copy()
    else:
        raise ValueError("Either data_path or X_new must be provided")
    
    # Extract features
    feature_names = ensemble.get("feature_names", [])
    if feature_names and all(feat in data.columns for feat in feature_names):
        X_predict = data[feature_names]
    else:
        X_predict = data.select_dtypes(include=[np.number])
    
    # Extract true labels if provided
    y_true = None
    if target_col and target_col in data.columns:
        y_true = data[target_col]
    
    # Make predictions
    task_type = ensemble.get("task_type")
    
    if task_type == "regression":
        result = predict_ensemble(
            ensemble=ensemble,
            X_new=X_predict,
            aggregation=aggregation,
            return_uncertainty=return_uncertainty,
            verbose=verbose,
        )
    elif task_type == "classification":
        result = predict_ensemble_classification(
            ensemble=ensemble,
            X_new=X_predict,
            return_proba=True,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    # Add ensemble info
    result["ensemble_info"] = {
        "n_models": ensemble["n_models"],
        "model_names": ensemble["model_names"],
        "task_type": task_type,
    }
    
    # Calculate metrics if requested
    if return_metrics and y_true is not None:
        metrics = _calculate_metrics(
            y_true=y_true,
            y_pred=result["predictions"],
            task_type=task_type,
            y_proba=result.get("probabilities"),
        )
        result["metrics"] = metrics
        
        if verbose:
            print("\n[load_and_predict_ensemble] Metrics:")
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {metric_name}: {value:.4f}")
    
    return result

def search_tanimoto(model, X_new, top_n=5):
    """
    Search for the most similar training samples based on Tanimoto similarity.
    
    This function calculates the Tanimoto similarity between the input features
    and the training samples used to train the model. It returns the top N
    most similar samples along with their similarity scores.
    
    Args:
        model: The trained model object (must have 'X_train' attribute)
        X_new: Feature vector for which to find similar samples (1D array)
        top_n: Number of top similar samples to return
    Returns:
        List of tuples containing (index, similarity_score) for the top N similar samples
    """    
    if not hasattr(model, "X_train"):
        raise ValueError("Model does not have 'X_train' attribute for similarity search")
    
    X_train = model.X_train  # shape: (n_samples, n_features)
    if X_new.ndim == 1:
        X_new = X_new.reshape(1, -1)  # shape: (1, n_features)

    # Calculate Tanimoto similarity    # Tanimoto similarity = (A . B) / (|A|^2 + |B|^2 - A . B)
    dot_product = np.dot(X_train, X_new.T).flatten()  # shape: (n_samples,)
    norm_train = np.sum(X_train ** 2, axis=1)  # shape: (n_samples,)
    norm_new = np.sum(X_new ** 2)  # scalar
    tanimoto_similarity = dot_product / (norm_train + norm_new - dot_product + 1e-10)  # shape: (n_samples,)

    # Get top N similar samples
    top_indices = np.argsort(tanimoto_similarity)[-top_n:][::-1]  # indices of top N samples
    top_similarities = tanimoto_similarity[top_indices]  # similarity scores of top N samples

    return list(zip(top_indices, top_similarities))
