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
import zipfile
from typing import Dict, Any, Optional, Union
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn


def save_model(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_path: str,
    model_name: str = None,
    scaler: Any = None,
    cv_results: Dict = None,
    ad_flags: pd.DataFrame = None,
    ad_thresholds: Dict = None,
    feature_names: list = None,
    metadata: Dict[str, Any] = None,
    compress: bool = False,
    task_type: str = None,
) -> Dict[str, str]:
    """
    Save a complete trained model with all artifacts for reproducibility.
    
    This function saves a trained model along with training/test data, preprocessing
    artifacts, cross-validation results, applicability domain information, and metadata.
    Works for both regression and classification models.
    
    Args:
        model: Trained model (sklearn-compatible estimator or wrapped classifier)
        X_train: Training feature matrix
        X_test: Test feature matrix
        y_train: Training target
        y_test: Test target
        output_path: Directory where the model will be saved
        model_name: Name for the saved model (auto-generated if None)
        scaler: Fitted preprocessing scaler (StandardScaler, RobustScaler, etc.)
        cv_results: Cross-validation results dictionary
        ad_flags: Applicability domain flags for test set
        ad_thresholds: Applicability domain thresholds calibrated on training set
        feature_names: List of feature names
        metadata: Additional metadata to store
        compress: If True, compress the saved model to a zip file
        task_type: Type of task ('regression' or 'classification'). Auto-detected if None.
        
    Returns:
        Dictionary with paths of all saved files
        
    Example:
        >>> from pharmatoxai.training import train_regression_model
        >>> model = train_regression_model(X_train, y_train)
        >>> saved = save_model(
        ...     model, X_train, X_test, y_train, y_test,
        ...     output_path='models',
        ...     model_name='my_qsar_model'
        ... )
        >>> print(f"Model saved at: {saved['model']}")
    """
    import platform
    import socket
    from sklearn.model_selection import GridSearchCV
    from sklearn.base import is_classifier
    # Ensure output directory exists
    os.makedirs(output_path, exist_ok=True)

    # Auto-generate model name if not provided
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"model_{timestamp}"
    
    # Auto-detect task type if not provided
    if task_type is None:
        task_type = _detect_task_type(model, y_train)
    
    # Create output directory
    full_path = os.path.join(output_path, model_name)
    os.makedirs(full_path, exist_ok=True)
    
    saved_files = {}
    
    # 1. Save model
    model_path = os.path.join(full_path, "model.pkl")
    joblib.dump(model, model_path)
    saved_files["model"] = model_path
    
    # 2. Save data
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)
    if not isinstance(y_train, pd.Series):
        y_train = pd.Series(y_train)

    X_train.to_csv(os.path.join(full_path, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(full_path, "X_test.csv"), index=False)
    pd.DataFrame({"target": y_train}).to_csv(
        os.path.join(full_path, "y_train.csv"), index=False
    )
    pd.DataFrame({"target": y_test}).to_csv(
        os.path.join(full_path, "y_test.csv"), index=False
    )
    
    saved_files["X_train"] = f"{full_path}/X_train.csv"
    saved_files["X_test"] = f"{full_path}/X_test.csv"
    saved_files["y_train"] = f"{full_path}/y_train.csv"
    saved_files["y_test"] = f"{full_path}/y_test.csv"
    
    # 3. Save scaler if provided
    if scaler is not None:
        scaler_path = os.path.join(full_path, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        saved_files["scaler"] = scaler_path
    
    # 4. Save CV results if provided
    if cv_results is not None:
        cv_path = os.path.join(full_path, "cv_results.pkl")
        with open(cv_path, "wb") as f:
            pickle.dump(cv_results, f)
        saved_files["cv_results"] = cv_path
    
    # 5. Save AD information if provided
    if ad_flags is not None:
        ad_flags.to_csv(os.path.join(full_path, "ad_flags.csv"), index=False)
        saved_files["ad_flags"] = f"{full_path}/ad_flags.csv"
    
    if ad_thresholds is not None:
        thresholds_path = os.path.join(full_path, "ad_thresholds.pkl")
        with open(thresholds_path, "wb") as f:
            pickle.dump(ad_thresholds, f)
        saved_files["ad_thresholds"] = thresholds_path
    
    # 6. Extract and save model parameters
    model_params = {}
    if hasattr(model, 'get_params'):
        try:
            model_params = model.get_params()
        except (AttributeError, TypeError, ValueError):
            pass
    
    if hasattr(model, 'best_params_'):
        model_params['best_params'] = model.best_params_
    
    # 7. Build comprehensive metadata
    full_metadata = {
        "model_name": model_name,
        "task_type": task_type,
        "model_type": type(model).__name__,
        "n_features": X_train.shape[1],
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "feature_names": feature_names if feature_names else X_train.columns.tolist(),
        "timestamp": datetime.now().isoformat(),
        "python_version": platform.python_version(),
        "user": os.getenv("USER", "unknown"),
        "hostname": socket.gethostname(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "model_params": model_params,
        "has_scaler": scaler is not None,
        "has_cv_results": cv_results is not None,
        "has_ad_info": (ad_flags is not None) or (ad_thresholds is not None),
        "saved_files": saved_files,
    }
    
    # Add user-provided metadata
    if metadata is not None:
        full_metadata.update(metadata)
    
    # Save metadata
    meta_path = os.path.join(full_path, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(full_metadata, f, indent=2, default=str)
    saved_files["metadata"] = meta_path
    
    # 8. Optional compression
    if compress:
        zip_path = f"{full_path}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(full_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, start=full_path)
                    zipf.write(file_path, arcname)
        print(f"Model compressed to: {zip_path}")
        saved_files["compressed"] = zip_path
    
    # Print summary
    print(f"Model saved successfully at: {full_path}")
    print(f"Task type: {task_type}")
    print(f"Model type: {type(model).__name__}")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Files saved: {len(saved_files)}")
    
    return saved_files


def load_model(
    model_path: str,
    load_data: bool = True,
    load_scaler: bool = True,
    load_cv_results: bool = False,
    load_ad_info: bool = False,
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
