"""
Model training utilities for classification tasks.

This module provides training functions for classification models, 
mirroring the functionality of training.py but adapted for classification problems.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import time
import pickle
import joblib
import os
from datetime import datetime

from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from scipy.stats import kurtosis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.feature_selection import VarianceThreshold


class ClassifierWithLabelEncoder:
    """
    Wrapper for classification models that handles label encoding transparently.
    
    This wrapper ensures predictions return original label space automatically,
    making it seamless for users to work with string or categorical labels.
    """
    
    def __init__(self, model, label_encoder=None):
        """
        Initialize wrapper with a fitted model and optional label encoder.
        
        Args:
            model: Fitted sklearn classifier or GridSearchCV object
            label_encoder: LabelEncoder used during training (optional)
        """
        self.model = model
        self.label_encoder = label_encoder
        self._is_encoded = label_encoder is not None
        
        # Store original classes for reference
        if self._is_encoded:
            self.classes_ = label_encoder.classes_
        elif hasattr(model, 'classes_'):
            self.classes_ = model.classes_
        else:
            self.classes_ = None
    
    def predict(self, X):
        """
        Predict class labels, automatically returning original label space.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions in original label space (before encoding)
        """
        y_pred_encoded = self.model.predict(X)
        
        if self._is_encoded:
            return self.label_encoder.inverse_transform(y_pred_encoded)
        return y_pred_encoded
    
    def predict_proba(self, X):
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        return self.model.predict_proba(X)
    
    def predict_encoded(self, X):
        """
        Predict class labels in encoded space (numeric).
        
        Useful for internal operations that require encoded labels.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions in encoded label space (numeric)
        """
        return self.model.predict(X)
    
    def transform_labels(self, y):
        """
        Transform labels from original to encoded space.
        
        Args:
            y: Labels in original space
            
        Returns:
            Labels in encoded space (numeric)
        """
        if self._is_encoded:
            if isinstance(y, pd.Series):
                return self.label_encoder.transform(y.values)
            return self.label_encoder.transform(y)
        return y
    
    def inverse_transform_labels(self, y):
        """
        Transform labels from encoded to original space.
        
        Args:
            y: Labels in encoded space
            
        Returns:
            Labels in original space
        """
        if self._is_encoded:
            if isinstance(y, pd.Series):
                return self.label_encoder.inverse_transform(y.values)
            return self.label_encoder.inverse_transform(y)
        return y
    
    def __getattr__(self, name):
        """
        Delegate attribute access to underlying model.
        """
        return getattr(self.model, name)
    
    def __repr__(self):
        return f"ClassifierWithLabelEncoder(model={self.model}, encoded={self._is_encoded})"


# python
def train_classification_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",
    run_rfe: bool = False,
    tune: bool = True,
    random_state: int = 42,
) -> Any:
    """
    Entrena un clasificador con preprocesado y opción de ajuste de hiperparámetros.

    Parámetros:
    - X: matriz de características (pandas.DataFrame).
    - y: variable objetivo (pandas.Series) con etiquetas binarias o multiclase.
    - model_type: uno de 'xgboost', 'random_forest', 'logistic', 'svc', 'lgbm'.
    - run_rfe: si True, aplicar RFE antes del entrenamiento.
    - tune: si True, usar GridSearchCV para ajuste de hiperparámetros.
    - random_state: semilla para reproducibilidad.

    Retorna:
    - Modelo ajustado: GridSearchCV si tune=True y hay param_grid, en caso contrario Pipeline ajustado.
    """
    import time
    import numpy as np
    import pandas as pd
    import warnings
    from sklearn.pipeline import Pipeline
    from sklearn.feature_selection import VarianceThreshold, RFE
    from sklearn.preprocessing import RobustScaler, StandardScaler, LabelEncoder
    from sklearn.model_selection import GridSearchCV
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    warnings.filterwarnings("ignore")

    # 1) Limpieza básica: mantener solo filas con y no nulo
    # Convert y to pandas Series if it isn't already
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    
    mask = y.notnull()
    X_clean = X.loc[mask].copy()
    y_clean = y.loc[mask].copy()

    if X_clean.shape[0] == 0 or y_clean.shape[0] == 0:
        raise ValueError("No hay muestras con valores válidos en X o y después de eliminar NaNs.")

    # 2) Comprobar al menos dos clases
    unique_labels = pd.unique(y_clean)
    if unique_labels.size < 2:
        raise ValueError("y debe contener al menos dos clases para entrenar un clasificador.")

    # 3) Codificar etiquetas si son no enteras / objetos / categóricas
    label_encoder = None
    needs_encoding = (
        not np.issubdtype(y_clean.dtype, np.integer)
        or y_clean.dtype.kind == "O"
        or str(y_clean.dtype).startswith("category")
    )
    if needs_encoding:
        label_encoder = LabelEncoder()
        y_for_fit = label_encoder.fit_transform(y_clean.values)
    else:
        y_for_fit = y_clean.values

    n_classes = len(np.unique(y_for_fit))
    if n_classes < 2:
        raise ValueError("Se requieren al menos dos clases distintas después del encoding.")

    # 4) Selección del escalador por kurtosis (si aplica)
    avg_kurt = X_clean.apply(lambda col: col.kurt()).mean()
    scaler = RobustScaler() if avg_kurt > 3 else StandardScaler()

    # 5) Definición del estimador base y grilla de parámetros
    mtype = model_type.lower()
    if mtype == "xgboost":
        base_estimator = XGBClassifier(
            random_state=random_state, n_jobs=-1, tree_method="hist", eval_metric="logloss"
        )
        param_grid = {
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1],
            "n_estimators": [100, 300],
            "subsample": [0.8, 1.0],
        }
    elif mtype == "random_forest":
        base_estimator = RandomForestClassifier(random_state=random_state, n_jobs=-1)
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [10, 20, None],
            "min_samples_leaf": [1, 2, 4],
        }
    elif mtype == "logistic":
        base_estimator = LogisticRegression(random_state=random_state, max_iter=5000)
        param_grid = {"C": [0.01, 0.1, 1.0, 10.0], "penalty": ["l2"]}
    elif mtype == "svc":
        base_estimator = SVC(cache_size=1000, probability=True, random_state=random_state)
        param_grid = {"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"], "kernel": ["rbf"]}
    elif mtype == "lgbm":
        base_estimator = LGBMClassifier(random_state=random_state, n_jobs=-1, verbose=-1)
        param_grid = {
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1],
            "n_estimators": [100, 300],
            "subsample": [0.8, 1.0],
        }
    else:
        raise ValueError(
            "model_type desconocido. Use 'xgboost', 'random_forest', 'logistic', 'svc' o 'lgbm'."
        )

    # 6) Construir pipeline de características
    pipeline_steps = [("variance_filter", VarianceThreshold(threshold=0.01))]
    if mtype in ["logistic", "svc"]:
        pipeline_steps.append(("scaler", scaler))

    if run_rfe:
        if mtype in ["xgboost", "random_forest"]:
            rfe_estimator = RandomForestClassifier(
                n_estimators=50, max_depth=5, random_state=random_state, n_jobs=-1
            )
        else:
            rfe_estimator = base_estimator
        n_features_to_select = max(int(X_clean.shape[1] * 0.5), 10)
        rfe = RFE(estimator=rfe_estimator, n_features_to_select=n_features_to_select, step=0.1)
        pipeline_steps.append(("rfe", rfe))

    pipeline_steps.append(("classifier", base_estimator))
    model_pipeline = Pipeline(pipeline_steps)

    # 7) Escoger scoring compatible
    if n_classes == 2:
        scoring = "roc_auc"
    else:
        scoring = "roc_auc_ovr_weighted"

    # 8) GridSearchCV opcional
    if tune and param_grid:
        prefixed_grid = {f"classifier__{k}": v for k, v in param_grid.items()}
        cv_model = GridSearchCV(
            estimator=model_pipeline,
            param_grid=prefixed_grid,
            cv=5,
            scoring=scoring,
            n_jobs=-1,
            verbose=0,
            error_score="raise",
        )
    else:
        cv_model = model_pipeline

    # 9) Ajustar usando las etiquetas codificadas
    start_time = time.perf_counter()
    cv_model.fit(X_clean, y_for_fit)
    _ = time.perf_counter() - start_time  # tiempo medido pero no impreso

    # 10) Envolver el modelo con ClassifierWithLabelEncoder para manejo automático de etiquetas
    wrapped_model = ClassifierWithLabelEncoder(cv_model, label_encoder)
    
    return wrapped_model


# Alias for backward compatibility
train_model_classification = train_classification_model



def _get_classifier_instance(model_type: str, **kwargs):
    """
    Create and return a classifier instance for the given model type.

    Args:
        model_type: Type of model to instantiate
        **kwargs: Additional parameters to pass to the model constructor

    Returns:
        Instantiated model object

    Example:
        model = _get_classifier_instance('xgboost', random_state=42)
    """
    model_type = model_type.lower()

    if model_type == "xgboost":
        from xgboost import XGBClassifier

        defaults = {"random_state": 42, "eval_metric": "logloss"}
        defaults.update(kwargs)
        return XGBClassifier(**defaults)
    elif model_type == "lgbm":
        from lightgbm import LGBMClassifier

        defaults = {"random_state": 42, "verbose": -1}
        defaults.update(kwargs)
        return LGBMClassifier(**defaults)
    elif model_type == "catboost":
        from catboost import CatBoostClassifier

        defaults = {"random_seed": 42, "verbose": 0}
        defaults.update(kwargs)
        return CatBoostClassifier(**defaults)
    elif model_type == "random_forest":
        defaults = {"random_state": 42}
        defaults.update(kwargs)
        return RandomForestClassifier(**defaults)
    elif model_type == "svc":
        defaults = {"probability": True}
        defaults.update(kwargs)
        return SVC(**defaults)
    elif model_type == "logistic":
        defaults = {"random_state": 42}
        defaults.update(kwargs)
        return LogisticRegression(**defaults)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_default_params_classification(model_type: str) -> Dict[str, list]:
    """
    Get default hyperparameter grids for different classification models.

    Args:
        model_type: Type of model ('xgboost', 'svc', 'lgbm', 'random_forest', 'logistic')

    Returns:
        Dictionary of hyperparameter grids

    Example:
        grid = get_default_params_classification("random_forest")
    """
    if model_type.lower() == "xgboost":
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1, 0.3],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        }
    elif model_type.lower() == "svc":
        return {
            "C": [0.1, 1.0, 10.0, 100.0],
            "gamma": ["scale", "auto"],
            "kernel": ["rbf", "linear"],
        }
    elif model_type.lower() == "lgbm":
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1, 0.3],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "num_leaves": [31, 63, 127],
        }
    elif model_type.lower() == "random_forest":
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "bootstrap": [True, False],
        }
    elif model_type.lower() == "catboost":
        return {
            "iterations": [100, 200, 300],
            "depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1, 0.3],
            "l2_leaf_reg": [1, 3, 5],
        }
    elif model_type.lower() == "logistic":
        return {
            "C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "penalty": ["l1", "l2"],
            "solver": ["liblinear", "saga"],
        }
    else:
        raise ValueError(f"Unknown model type: {model_type}")



def grid_search_cv_classification(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
    param_grid: Dict[str, list] = None,
    cv: int = 5,
    scoring: str = "roc_auc",
    n_jobs: int = -1,
    random_state: int = 42,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Perform grid search with cross-validation for classification.
    
    Automatically handles label encoding for non-numeric labels and returns
    a wrapped model that transforms predictions back to original label space.

    Args:
        X_train: Training features
        y_train: Training target (can be strings, numeric, or categorical)
        model_type: Type of model ('xgboost', 'svc', 'lgbm', 'random_forest', 'logistic')
        param_grid: Hyperparameter grid (uses defaults if None)
        cv: Number of cross-validation folds
        scoring: Scoring metric
        n_jobs: Number of parallel jobs
        random_state: Random state for reproducibility

    Returns:
        Tuple of (best model wrapped with label encoder, best parameters)

    Example:
        model, params = grid_search_cv_classification(X_train, y_train, model_type="svc")
    """
    # Convert y_train to pandas Series if needed for consistent dtype checking
    if not isinstance(y_train, pd.Series):
        y_train = pd.Series(y_train)
    
    # Check if labels need encoding
    label_encoder = None
    y_train_values = y_train.values if hasattr(y_train, 'values') else y_train
    needs_encoding = (
        not np.issubdtype(pd.Series(y_train_values).dtype, np.integer)
        or pd.Series(y_train_values).dtype.kind == "O"
        or str(pd.Series(y_train_values).dtype).startswith("category")
    )
    
    if needs_encoding:
        label_encoder = LabelEncoder()
        y_train_encoded = label_encoder.fit_transform(y_train_values)
    else:
        y_train_encoded = y_train_values
    
    base_model = _get_classifier_instance(model_type, random_state=random_state)

    if param_grid is None:
        param_grid = get_default_params_classification(model_type)

    if not param_grid:
        raise ValueError(
            "Parameter grid is empty. Please provide valid hyperparameters for grid search."
        )
    
    # Adjust scoring for multiclass if needed
    n_classes = len(np.unique(y_train_encoded))
    if scoring == "roc_auc" and n_classes > 2:
        scoring = "roc_auc_ovr_weighted"

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=1,
    )

    grid_search.fit(X_train, y_train_encoded)

    print(f"\nBest parameters for {model_type}:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    # Wrap the best estimator with label encoder if needed
    wrapped_model = ClassifierWithLabelEncoder(grid_search.best_estimator_, label_encoder)

    return wrapped_model, grid_search.best_params_


def cross_validate_classification(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    return_train_score: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Perform cross-validation with multiple classification metrics.
    
    Note: This function expects an untrained base estimator (not a trained model).
    For wrapped ClassifierWithLabelEncoder models, pass the underlying model.

    Args:
        model: Untrained classifier (e.g., RandomForestClassifier())
        X: Feature matrix
        y: Target variable (original labels, will be encoded if needed)
        cv: Number of cross-validation folds
        return_train_score: If True, return training scores

    Returns:
        Dictionary with cross-validation results and summary

    Example:
        from sklearn.ensemble import RandomForestClassifier
        base_model = RandomForestClassifier(random_state=42)
        results = cross_validate_classification(base_model, X_train, y_train, cv=5)
    """
    # Convert y to pandas Series if needed
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    
    # Check if we need to encode labels
    needs_encoding = (
        not np.issubdtype(y.dtype, np.integer)
        or y.dtype.kind == "O"
        or str(y.dtype).startswith("category")
    )
    
    if needs_encoding:
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y.values)
    else:
        y_encoded = y.values
    
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    
    # Adjust scoring for multiclass
    n_classes = len(np.unique(y_encoded))
    if n_classes > 2:
        scoring["roc_auc"] = "roc_auc_ovr_weighted"

    cv_results = cross_validate(
        model,
        X,
        y_encoded,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=return_train_score,
        return_estimator=True,
    )

    results = {}
    metrics = list(scoring.keys())

    for metric in metrics:
        test_scores = cv_results[f"test_{metric}"]
        train_scores = cv_results[f"train_{metric}"]

        df_metric = pd.DataFrame({
            "fold": range(1, cv + 1),
            "train_score": train_scores,
            "test_score": test_scores,
        })
        results[metric] = df_metric

    # Summary
    print(f"{'=' * 60}")
    print(f"CV CLASSIFICATION ({cv}-fold) - {type(model).__name__}")
    print(f"{'=' * 60}")

    summary = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Balanced_Acc", "Precision", "Recall", "F1", "ROC_AUC"],
            "Test_Mean": [
                results["accuracy"]["test_score"].mean(),
                results["balanced_accuracy"]["test_score"].mean(),
                results["precision"]["test_score"].mean(),
                results["recall"]["test_score"].mean(),
                results["f1"]["test_score"].mean(),
                results["roc_auc"]["test_score"].mean(),
            ],
            "Test_Std": [
                results["accuracy"]["test_score"].std(),
                results["balanced_accuracy"]["test_score"].std(),
                results["precision"]["test_score"].std(),
                results["recall"]["test_score"].std(),
                results["f1"]["test_score"].std(),
                results["roc_auc"]["test_score"].std(),
            ],
            "Train_Mean": [
                results["accuracy"]["train_score"].mean(),
                results["balanced_accuracy"]["train_score"].mean(),
                results["precision"]["train_score"].mean(),
                results["recall"]["train_score"].mean(),
                results["f1"]["train_score"].mean(),
                results["roc_auc"]["train_score"].mean(),
            ],
            "Overfitting(Gap)": [
                results["accuracy"]["train_score"].mean() - results["accuracy"]["test_score"].mean(),
                results["balanced_accuracy"]["train_score"].mean() - results["balanced_accuracy"]["test_score"].mean(),
                "-",
                "-",
                "-",
                "-",
            ],
        }
    ).round(4)

    print(summary.to_string(index=False))

    return {
        "summary": summary,
        "detailed": results,
        "cv_objects": cv_results,
    }


def save_classification_experiment(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: Any = None,
    cv_results: Dict = None,
    output_dir: str = "experiment_classification",
    experiment_name: str = None,
    compress: bool = False,
) -> Dict[str, str]:
    """
    Save complete classification experiment for reproducibility.

    Args:
        model: Trained classifier
        X_train, X_test, y_train, y_test: Complete datasets
        scaler: Scaler used (StandardScaler, etc.)
        cv_results: Cross-validation results
        output_dir: Output directory
        experiment_name: Experiment name (auto-generated if None)
        compress: If True, compress experiment to zip

    Returns:
        Dict with paths of saved files

    Example:
        saved = save_classification_experiment(
            model, X_train, X_test, y_train, y_test, experiment_name="exp_v1"
        )
    """
    if experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"classification_experiment_{timestamp}"

    full_path = os.path.join(output_dir, experiment_name)
    os.makedirs(full_path, exist_ok=True)

    saved_files = {}

    # 1. Model
    model_path = os.path.join(full_path, "model.pkl")
    joblib.dump(model, model_path)
    saved_files["model"] = model_path

    # 2. Data
    X_train.to_csv(os.path.join(full_path, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(full_path, "X_test.csv"), index=False)
    pd.DataFrame({"y_train": y_train}).to_csv(
        os.path.join(full_path, "y_train.csv"), index=False
    )
    pd.DataFrame({"y_test": y_test}).to_csv(
        os.path.join(full_path, "y_test.csv"), index=False
    )

    saved_files["X_train"] = f"{full_path}/X_train.csv"
    saved_files["X_test"] = f"{full_path}/X_test.csv"
    saved_files["y_train"] = f"{full_path}/y_train.csv"
    saved_files["y_test"] = f"{full_path}/y_test.csv"

    # 3. Scaler
    if scaler is not None:
        scaler_path = os.path.join(full_path, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        saved_files["scaler"] = scaler_path

    # 4. CV Results
    if cv_results is not None:
        cv_path = os.path.join(full_path, "cv_results.pkl")
        with open(cv_path, "wb") as f:
            pickle.dump(cv_results, f)
        saved_files["cv_results"] = cv_path

    # 5. Metadata
    metadata = {
        "experiment_name": experiment_name,
        "model_type": type(model).__name__,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features_selected": X_train.columns.tolist(),
        "timestamp": datetime.now().isoformat(),
        "saved_files": saved_files,
    }

    meta_path = os.path.join(full_path, "metadata.json")
    import json

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    saved_files["metadata"] = meta_path

    if compress:
        import zipfile

        zip_path = f"{full_path}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(full_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, start=full_path)
                    zipf.write(file_path, arcname)
        print(f"Experiment compressed to: {zip_path}")

    print(f"CLASSIFICATION EXPERIMENT saved at: {full_path}")
    print(f"Files: {len(saved_files)}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    return saved_files


def load_classification_experiment(experiment_path: str, print_info: bool = False) -> Dict[str, Any]:
    """
    Load complete classification experiment for reproducibility.

    Args:
        experiment_path: Path to experiment folder
        print_info: If True, print experiment summary

    Returns:
        Dict with model, data, scaler, CV results, etc.

    Example:
        loaded = load_classification_experiment('experiment_classification/model_v1')
    """
    import json

    meta_path = os.path.join(experiment_path, "metadata.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    loaded = {}

    # Load model
    model_path = metadata["saved_files"]["model"]
    loaded["model"] = joblib.load(model_path)

    # Load data
    loaded["X_train"] = pd.read_csv(metadata["saved_files"]["X_train"])
    loaded["X_test"] = pd.read_csv(metadata["saved_files"]["X_test"])
    loaded["y_train"] = pd.read_csv(metadata["saved_files"]["y_train"])["y_train"]
    loaded["y_test"] = pd.read_csv(metadata["saved_files"]["y_test"])["y_test"]

    # Scaler if exists
    if "scaler" in metadata["saved_files"]:
        loaded["scaler"] = joblib.load(metadata["saved_files"]["scaler"])

    # CV results if exists
    if "cv_results" in metadata["saved_files"]:
        with open(metadata["saved_files"]["cv_results"], "rb") as f:
            loaded["cv_results"] = pickle.load(f)

    if print_info:
        print(f"✅ Classification experiment loaded: {metadata['experiment_name']}")
        print(f"📊 {metadata['n_train']} train, {metadata['n_test']} test samples")
        print(f"Model: {type(loaded['model']).__name__}")

    return loaded
