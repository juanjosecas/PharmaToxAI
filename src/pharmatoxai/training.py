"""
Model training utilities with GridSearch and cross-validation.

This module provides training functions for both regression and classification tasks.
Supports multiple models out-of-the-box with sensible defaults.
"""

from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
import os
import pickle
import joblib
import numpy as np
import pandas as pd

import sklearn
from scipy.stats import norm, skew
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Lasso, LogisticRegression, Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC, SVR


# ============================================================
# Helper functions for lazy imports of optional dependencies
# ============================================================


def _get_xgboost_regressor():
    """Lazy import XGBoost regressor to handle optional dependency."""
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=100, random_state=42, n_jobs=-1, tree_method="hist"
        )
    except ImportError:
        raise ImportError(
            "XGBoost is not installed. Install it with: pip install xgboost"
        )


def _get_lightgbm_regressor():
    """Lazy import LightGBM regressor to handle optional dependency."""
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    except ImportError:
        raise ImportError(
            "LightGBM is not installed. Install it with: pip install lightgbm"
        )


def _get_xgboost_classifier():
    """Lazy import XGBoost classifier to handle optional dependency."""
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="logloss",
        )
    except ImportError:
        raise ImportError(
            "XGBoost is not installed. Install it with: pip install xgboost"
        )


def _get_lightgbm_classifier():
    """Lazy import LightGBM classifier to handle optional dependency."""
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    except ImportError:
        raise ImportError(
            "LightGBM is not installed. Install it with: pip install lightgbm"
        )


# detect GPU support


def detect_gpu_support(model_type: str, verbose: bool = True) -> bool:
    """
    Check if a given QSAR/QSPR model type supports GPU acceleration in this environment.

    Supports: xgboost, lgbm, catboost, hgb, mlp, gboost, random_forest, svr, knn, elasticnet, lasso.
    """
    import importlib
    import subprocess
    import torch

    model_type = model_type.lower()
    has_gpu = False
    reason = ""

    try:
        # Check CUDA availability (for frameworks like Torch)
        cuda_available = torch.cuda.is_available()
        # CUDA version
        cuda_version = torch.version.cuda
        # GPUs count
        gpu_count = torch.cuda.device_count()

        print(f"Detected {gpu_count} CUDA device(s), CUDA version: {cuda_version}")

    except Exception:
        cuda_available = False

    # ==========================================================
    # XGBoost
    # ==========================================================
    if model_type == "xgboost":
        try:
            import xgboost as xgb

            devices = xgb.rabit.get_num_visible_devices()
            if devices > 0:
                has_gpu = True
                reason = f"XGBoost GPU backend available ({devices} device(s))"
            elif cuda_available:
                has_gpu = True
                reason = "CUDA available; can use tree_method='gpu_hist'"
        except Exception as e:
            reason = f"No GPU backend detected for XGBoost ({e})"

    # ==========================================================
    # LightGBM
    # ==========================================================
    elif model_type == "lgbm":
        try:
            import lightgbm as lgb

            has_gpu = lgb.basic._LIB.LGBM_BoosterGetDevice is not None
            if has_gpu:
                reason = "LightGBM compiled with GPU support"
            else:
                reason = "LightGBM installed without GPU backend"
        except Exception as e:
            reason = f"LightGBM GPU check failed: {e}"

    # ==========================================================
    # CatBoost
    # ==========================================================
    elif model_type == "catboost":
        try:
            import catboost

            has_gpu = "GPU" in catboost.config.get_catboost_bin_type()
            reason = (
                "CatBoost GPU backend detected"
                if has_gpu
                else "CPU-only build of CatBoost"
            )
        except Exception as e:
            reason = f"CatBoost GPU check failed: {e}"

    # ==========================================================
    # Neural networks / MLP
    # ==========================================================
    elif model_type in ["mlp"]:
        has_gpu = cuda_available
        reason = (
            "PyTorch CUDA backend available"
            if cuda_available
            else "PyTorch running on CPU"
        )

    # ==========================================================
    # Scikit-learn models (RF, SVR, ElasticNet, etc.)
    # ==========================================================
    elif model_type in [
        "random_forest",
        "extratrees",
        "svr",
        "knn",
        "lasso",
        "elasticnet",
        "gboost",
        "hgb",
        "gpr",
    ]:
        has_gpu = False
        reason = "Scikit-learn algorithms are CPU-only (no GPU backend)"

    else:
        reason = "Unknown model type or unsupported for GPU detection"

    if verbose:
        print(f"Model type: {model_type}")
        print(f"GPU supported: {'Yes' if has_gpu else 'No'}")
        print(f"Details: {reason}")

        # Optional: check hardware visibility
        try:
            subprocess.run(
                ["nvidia-smi"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
        except Exception:
            print(
                "⚠️  No NVIDIA driver or GPU detected by system (nvidia-smi not found)."
            )

    return has_gpu



def make_param_grid(model_type: str, mode: str = "balanced") -> Dict[str, list]:
    """
    Generate sensible parameter grids for QSAR/QSPR hyperparameter tuning.

    Supports:
        'xgboost', 'lgbm', 'catboost', 'random_forest', 'extratrees',
        'gboost', 'knn', 'svr', 'lasso', 'elasticnet', 'gpr', 'hgb', 'mlp'

    Args:
        model_type: Name of the algorithm
        mode: Tuning depth ("minimal", "balanced", "extensive")

    Returns:
        dict: parameter grid for hyperparameter search
    """
    model_type = model_type.lower()
    mode = mode.lower()

    # Helper for compact grid control
    def grid(low, mid, high):
        if mode == "minimal":
            return mid
        elif mode == "balanced":
            return low + mid
        else:  # extensive
            return low + mid + high

    # ==========================================================
    # XGBoost
    # ==========================================================
    if model_type == "xgboost":
        return {
            "n_estimators": grid([200], [400], [800]),
            "max_depth": grid([3], [4, 5], [6]),
            "learning_rate": grid([0.05], [0.01, 0.1], [0.005, 0.2]),
            "subsample": grid([0.8], [0.6, 1.0], [0.5]),
            "colsample_bytree": grid([0.8], [0.6, 1.0], [0.5]),
            "gamma": grid([0], [0.1, 0.3], [0.5]),
            "min_child_weight": grid([3], [5, 10], [15]),
            "reg_alpha": grid([0.1], [0.0, 0.5], [1.0]),
            "reg_lambda": grid([1.0], [0.5, 2.0], [3.0]),
        }

    # ==========================================================
    # LightGBM
    # ==========================================================
    elif model_type == "lgbm":
        return {
            "n_estimators": grid([300], [600], [1000]),
            "learning_rate": grid([0.05], [0.01, 0.1], [0.005, 0.2]),
            "max_depth": grid([5], [10, -1], [15]),
            "num_leaves": grid([15], [31, 63], [127]),
            "min_child_samples": grid([10], [20, 40], [60]),
            "feature_fraction": grid([0.8], [0.6, 1.0], [0.5]),
            "bagging_fraction": grid([0.8], [0.6, 1.0], [0.5]),
            "reg_alpha": grid([0.1], [0.0, 0.5], [1.0]),
            "reg_lambda": grid([1.0], [0.5, 2.0], [3.0]),
        }

    # ==========================================================
    # CatBoost
    # ==========================================================
    elif model_type == "catboost":
        return {
            "iterations": grid([300], [600], [1000]),
            "depth": grid([4], [6, 8], [10]),
            "learning_rate": grid([0.05], [0.01, 0.1], [0.005, 0.2]),
            "l2_leaf_reg": grid([3], [1, 5, 7], [9]),
            "bagging_temperature": grid([1.0], [0.5, 2.0], [3.0]),
            "subsample": grid([0.8], [0.6, 1.0], [0.5]),
        }

    # ==========================================================
    # Random Forest / Extra Trees
    # ==========================================================
    elif model_type in ["random_forest", "extratrees"]:
        return {
            "n_estimators": grid([300], [600], [1000]),
            "max_depth": grid([10], [20, None], [30]),
            "min_samples_split": grid([3], [5, 10], [15]),
            "min_samples_leaf": grid([2], [4, 8], [12]),
            "max_features": grid(["sqrt"], ["log2", 0.5], [0.3]),
            "bootstrap": [True],
        }

    # ==========================================================
    # Gradient Boosting (sklearn)
    # ==========================================================
    elif model_type == "gboost":
        return {
            "n_estimators": grid([200], [400, 600], [800]),
            "learning_rate": grid([0.05], [0.01, 0.1], [0.005, 0.2]),
            "max_depth": grid([3], [4, 5], [6]),
            "subsample": grid([0.8], [0.6, 1.0], [0.5]),
            "min_samples_leaf": grid([2], [4, 6], [8]),
        }

    # ==========================================================
    # Support Vector Regressor
    # ==========================================================
    elif model_type == "svr":
        return {
            "kernel": ["rbf"],
            "C": grid([0.1], [1, 10], [50]),
            "epsilon": grid([0.1], [0.01, 0.2], [0.3]),
            "gamma": grid(["scale"], [0.01, 0.1], [1]),
        }

    # ==========================================================
    # LASSO / ElasticNet
    # ==========================================================
    elif model_type in ["lasso", "elasticnet"]:
        grid_alpha = np.logspace(-3, 1, 5).tolist()
        return {
            "alpha": grid_alpha,
            "l1_ratio": grid([0.5], [0.2, 0.8], [0.1, 0.9])
            if model_type == "elasticnet"
            else [1.0],
            "max_iter": [5000],
        }

    # ==========================================================
    # Gaussian Process Regressor
    # ==========================================================
    elif model_type == "gpr":
        return {
            "alpha": grid([1e-2], [1e-3, 1e-1], [1e-4, 1e-2, 1.0]),
            "normalize_y": [True, False],
        }

    # ==========================================================
    # Histogram Gradient Boosting (HGB)
    # ==========================================================
    elif model_type == "hgb":
        return {
            "max_depth": grid([5], [10, None], [15]),
            "learning_rate": grid([0.05], [0.01, 0.1], [0.005, 0.2]),
            "l2_regularization": grid([0.0], [0.1, 0.5], [1.0]),
            "max_leaf_nodes": grid([31], [63, 127], [255]),
        }

    # ==========================================================
    # KNN Regressor
    # ==========================================================
    elif model_type == "knn":
        return {
            "n_neighbors": grid([3], [5, 7], [9, 11]),
            "weights": ["uniform", "distance"],
            "p": [1, 2],  # 1=Manhattan, 2=Euclidean
        }

    # ==========================================================
    # MLP Regressor
    # ==========================================================
    elif model_type == "mlp":
        return {
            "hidden_layer_sizes": grid(
                [(50,), (100,)], [(50, 50), (100, 50)], [(100, 100, 50)]
            ),
            "activation": ["relu", "tanh"],
            "alpha": grid([0.0001], [0.001, 0.01], [0.1]),
            "learning_rate_init": grid([0.001], [0.01], [0.0005, 0.05]),
            "max_iter": [500],
        }

    else:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Supported types: xgboost, lgbm, catboost, random_forest, extratrees, gboost, knn, svr, lasso, elasticnet, gpr, hgb, mlp."
        )


from itertools import product


def estimate_grid_size(param_grid: dict, cv: int = 5, n_jobs: int = 1) -> None:
    """
    Estimate the total number of model fits for a given param grid and CV.
    Prints total combinations, total CV fits, and rough computational cost.

    Args:
        param_grid (dict): parameter grid as used in GridSearchCV
        cv (int): number of CV folds
        n_jobs (int): parallel jobs (for estimation)
    """
    total_combinations = 1
    for k, v in param_grid.items():
        if isinstance(v, (list, tuple, np.ndarray)):
            total_combinations *= len(v)
        else:
            total_combinations *= 1

    total_cv_fits = total_combinations * cv
    effective_jobs = max(1, n_jobs)

    print("Grid Size Estimation")
    print(f"{'Total combinations:':25s} {total_combinations:,}")
    print(f"{'CV folds:':25s} {cv}")
    print(f"{'Total model fits:':25s} {total_cv_fits:,}")
    print(f"{'Parallel jobs (n_jobs):':25s} {effective_jobs}")
    print(f"{'Effective serial fits:':25s} {int(total_cv_fits / effective_jobs):,}")
    print("Expected time grows linearly with total_cv_fits.")
    print("You can use mode='minimal' or RandomizedSearchCV for faster tuning.")

def qsar_consensus_scorer(y_true, y_pred):
    """
    Penaliza el MAE si el R2 es mediocre (< 0.5).
    Optimizado para pIC50 en PharmaToxAI.
    """
    from sklearn.metrics import make_scorer, mean_absolute_error, r2_score
    
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # Si el R2 es malo, castigamos el MAE artificialmente
    penalty = 1.0 if r2 < 0.5 else 0.0

    # Retornamos negativo porque sklearn maximiza
    return -(mae + penalty)




def train_qsar_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",  # 'xgboost', 'random_forest', 'lasso', 'svr', 'lgbm', 'catboost', 'elasticnet', 'extratrees', 'gboost', 'knn', 'gpr', 'hgb', 'mlp'
    run_rfe: bool = False,
    transform_target: bool = True,
    transform_method: Optional[str] = None,
    tune: bool = True,
    use_cv: bool = True,
    random_state: int = 42,
    verbose: int = 1,  # 0: silent, 1: normal, 2: detailed
    reg_params: Optional[Dict[str, Any]] = None,
    use_random_search: bool = False,
    n_jobs: int = -1,
    scoring: list[str | list] = [
        "neg_root_mean_squared_error",
        "neg_mean_absolute_error",
        "r2",
    ],  # all possible options in sklearn: https://scikit-learn.org/stable/modules/model_evaluation.html#scoring-parameter, it can even be a list or a callable. Example: ['neg_root_mean_squared_error', 'neg_mean_absolute_error', 'r2']
    reg: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Advanced QSAR model training with robust preprocessing and optional hyperparameter tuning.
    Compatible with XGBoost, LightGBM, RandomForest, Lasso, and SVR.

    Set use_cv=False to skip CV during tuning for faster iterations, and
    run cross_validate_model() afterwards for proper evaluation.
    """

    import time, warnings, logging
    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.feature_selection import VarianceThreshold, RFE
    from sklearn.preprocessing import (
        RobustScaler,
        StandardScaler,
        PowerTransformer,
        QuantileTransformer,
        FunctionTransformer,
    )
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.utils.validation import check_X_y
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    warnings.filterwarnings("ignore")
    logging.getLogger("xgboost").setLevel(logging.ERROR)
    logging.getLogger("lightgbm").setLevel(logging.ERROR)

    # ------------------------------------------------------------
    # 1. Limpieza inicial y validación de entrada
    # ------------------------------------------------------------
    # Detect dynamically which parameter exists, i dont like this ugly patch
    import inspect

    if "force_all_finite" in inspect.signature(check_X_y).parameters:
        X, y = check_X_y(X, y, force_all_finite="allow-nan")
    else:
        X, y = check_X_y(X, y, ensure_all_finite=False)
    mask = ~pd.isna(y)
    X_clean, y_clean = X[mask], y[mask]
    if len(y_clean) == 0:
        raise ValueError("All target values are NaN; cannot train model.")

    if verbose >= 1:
        print(f"[train_qsar_model] Training samples after cleanup: {len(y_clean)}")

    # ------------------------------------------------------------
    # 2. Escalado inteligente por curtosis
    # ------------------------------------------------------------
    avg_kurt = pd.DataFrame(X_clean).kurt().mean()
    scaler = RobustScaler() if avg_kurt > 3 else StandardScaler()
    if verbose >= 1:
        print(
            f"[train_qsar_model] Avg kurtosis={avg_kurt:.2f} → using {'RobustScaler' if avg_kurt > 3 else 'StandardScaler'}"
        )

    # ------------------------------------------------------------
    # 3. Selección de modelo y grilla
    # ------------------------------------------------------------
    model_type = model_type.lower()
    # if i want to use other key names later, i can map them here. Like xgb, lgbm, rf, etc.

    model_aliases = {"xgb": "xgboost", "lgb": "lgbm", "rf": "random_forest"}
    if model_type in model_aliases:
        model_type = model_aliases[model_type]
    else:
        model_type = model_type

    if model_type == "xgboost":
        base_estimator = XGBRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
            objective="reg:squarederror",  # CAMBIO CRÍTICO: Menos sensible a esos outliers azules
            n_estimators=500,
            learning_rate=0.01,  # Más lento para no sobreajustar rápido
            max_depth=3,  # Árboles más cortos (stumps) para generalizar
            subsample=0.7,
            colsample_bytree=0.6,  # Obligalo a usar menos descriptores por árbol
            reg_lambda=20.0,  # Duplicá L2
            reg_alpha=1.0,  # Aumentá L1 para limpiar descriptores basura
            gamma=0.5,  # Penalidad de partición más severa
            min_child_weight=5,  # Exigí más moléculas por hoja para validar una regla
            max_features="sqrt"  # Similar a Random Forest
        )
        param_grid = {
            "max_depth": [3, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1],
            "n_estimators": [200, 500, 1000],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0],
            "reg_alpha": [0.0, 0.1, 0.5],
            "min_child_weight": [1, 3, 5],
        }
    elif model_type == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        base_estimator = RandomForestRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            bootstrap=True,
            # Modificaciones para QSAR:
            n_estimators=400,           # Suficiente para que la varianza converja
            max_depth=15,               # Evita que el modelo aprenda cada molécula de memoria
            min_samples_leaf=3,         # Exige que al menos 3 moléculas compartan patrón
            max_features="sqrt",        # Típico para descriptores. Si usas fingerprints, probá 0.3
            max_samples=0.8,            # Proporción del dataset para cada árbol
            oob_score=True              # Validación cruzada "gratis" durante el entrenamiento
        )
        param_grid = {
            "n_estimators": [200, 500, 800],
            "max_depth": [None, 10, 20, 40],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", "log2", 0.8],
        }
    elif model_type == "lasso":
        from sklearn.linear_model import Lasso
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline

        base_estimator = Pipeline([
            ('scaler', StandardScaler()), 
            ('model', Lasso(
                alpha=0.01,           # Valor inicial más realista para QSAR
                random_state=random_state,
                max_iter=100000,      # Aumentado para asegurar convergencia
                tol=1e-4,             # Tolerancia para el gradiente
                selection='cyclic'    # 'random' puede ser más rápido en datasets grandes
            ))
        ])
        param_grid = {
            "alpha": [1e-3, 1e-2, 1e-1, 1, 10], 
            "tol": [1e-3, 1e-4]
        }
    elif model_type == "svr":
        from sklearn.svm import SVR
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline

        # Pipeline obligatorio para evitar leak de datos y asegurar escalado
        base_estimator = Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVR(cache_size=2000))
        ])
        
        param_grid = {
            "model__C": [0.1, 1.0, 10.0, 100.0, 1000.0], # Ampliado para capturar márgenes duros
            "model__epsilon": [0.05, 0.1, 0.2, 0.5],     # Acorde al error típico de pIC50/pLD50
            "model__kernel": ["rbf"],                    # RBF es superior para SAR no lineal
            "model__gamma": ["scale", "auto", 0.01, 0.1] # Crucial para la "curvatura" del modelo
        }
    elif model_type == "lgbm":
        base_estimator = LGBMRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            objective="regression",
            boosting_type="gbdt",
            # Ajustes para PharmaToxAI:
            n_estimators=1000,          # Usar muchos con early_stopping
            learning_rate=0.03,         # Paso lento para no pasarse del mínimo
            num_leaves=20,              # Valor bajo para evitar sobreajuste
            max_depth=7,                # Limite adicional a num_leaves
            min_child_samples=10,       # Mínimo de moléculas por hoja
            subsample=0.8,              # Bagging de filas
            colsample_bytree=0.7,       # Bagging de descriptores
            reg_alpha=0.1,              # L1 para descriptores irrelevantes
            reg_lambda=0.1              # L2 para estabilidad de pesos
        )
        param_grid = {
            "num_leaves": [31, 63, 127],
            "max_depth": [-1, 10, 20],
            "learning_rate": [0.01, 0.05, 0.1],
            "n_estimators": [200, 500, 1000],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "min_child_samples": [5, 10, 20],
        }
    elif model_type == "catboost":
        from catboost import CatBoostRegressor

        base_estimator = CatBoostRegressor(
            random_state=random_state,
            thread_count=n_jobs,
            loss_function=scoring,
            verbose=0,
            allow_writing_files=False,
            # Ajustes específicos para PharmaToxAI:
            iterations=1000,
            learning_rate=0.05,
            depth=6,                         # Profundidad 6 es el "sweet spot" en química
            l2_leaf_reg=5.0,                 # Regularización L2 más agresiva
            bootstrap_type='Bernoulli',      # Mejor para datasets de tamaño medio
            subsample=0.8,
            leaf_estimation_iterations=10,   # Mejora la precisión de los valores en las hojas
            od_type='Iter',                  # Detector de sobreajuste
            od_wait=50                       # Espera 50 iteraciones antes de cortar
        )
        param_grid = {
            "depth": [4, 6, 8, 10],
            "learning_rate": [0.01, 0.05, 0.1],
            "iterations": [500, 1000, 1500],
            "l2_leaf_reg": [1, 3, 5, 7],
            "bagging_temperature": [0, 0.5, 1],
        }
    elif model_type == "elasticnet":
        from sklearn.linear_model import ElasticNet

        base_estimator = ElasticNet(random_state=random_state, max_iter=10000)
        param_grid = {
            "alpha": [1e-3, 1e-2, 1e-1, 1, 10],
            "l1_ratio": [0.2, 0.5, 0.8],
        }
    elif model_type == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor

        base_estimator = ExtraTreesRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            bootstrap=False,
        )
        param_grid = {
            "n_estimators": [300, 600, 1000],
            "max_depth": [None, 10, 30],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 0.8],
        }
    elif model_type == "gboost":
        from sklearn.ensemble import GradientBoostingRegressor

        base_estimator = GradientBoostingRegressor(random_state=random_state)
        param_grid = {
            "n_estimators": [200, 500, 1000],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 5, 7],
            "subsample": [0.7, 1.0],
        }
    elif model_type == "knn":
        from sklearn.neighbors import KNeighborsRegressor

        base_estimator = KNeighborsRegressor(n_jobs=n_jobs)
        param_grid = {
            "n_neighbors": [3, 5, 7, 11],
            "weights": ["uniform", "distance"],
            "p": [1, 2],  # 1=Manhattan, 2=Euclidean
        }
    elif model_type == "gpr":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

        kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0)
        base_estimator = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-6, normalize_y=True
        )
        param_grid = {
            "alpha": [1e-6, 1e-4, 1e-2],
            "kernel": [C(1.0) * RBF(0.5), C(1.0) * RBF(1.0)],
        }
    elif model_type == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor

        base_estimator = HistGradientBoostingRegressor(random_state=random_state)
        param_grid = {
            "max_depth": [3, 5, 10],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_iter": [200, 500, 1000],
            "l2_regularization": [0.0, 0.1, 0.5],
        }
    elif model_type == "mlp":
        from sklearn.neural_network import MLPRegressor

        base_estimator = MLPRegressor(random_state=random_state, max_iter=1000)
        param_grid = {
            "hidden_layer_sizes": [(64, 32), (128, 64, 32)],
            "activation": ["relu", "tanh"],
            "alpha": [1e-4, 1e-3, 1e-2],
            "learning_rate_init": [1e-3, 5e-3],
        }
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # ------------------------------------------------------------
    # 4. Aplicar parámetros personalizados (reg_params)
    # ------------------------------------------------------------
    if reg_params:
        for k, v in reg_params.items():
            if isinstance(v, list):
                param_grid[k] = v
            else:
                try:
                    base_estimator.set_params(**{k: v})
                except Exception and verbose >= 2:
                    print(f"[train_qsar_model] Could not set {k}={v}")

    # ------------------------------------------------------------
    # 5. Pipeline de características (modificación para RFE dinámico)
    # ------------------------------------------------------------
    pipeline_steps = [("variance", VarianceThreshold(0.01))]
    if model_type in ["lasso", "svr"]:
        pipeline_steps.append(("scaler", scaler))

    if run_rfe:
        # Usamos un valor temporal, el GridSearch lo sobreescribirá
        selector = RFE(estimator=base_estimator, step=0.1)
        pipeline_steps.append(("rfe", selector))

    pipeline_steps.append(("regressor", base_estimator))
    feature_pipeline = Pipeline(pipeline_steps)

    # ------------------------------------------------------------
    # 6. Transformación del target
    # ------------------------------------------------------------
    transformer = None
    if transform_target:
        if transform_method == "quantile_uniform":
            transformer = QuantileTransformer(
                output_distribution="uniform", n_quantiles=min(len(y_clean), 500)
            )
        elif transform_method == "quantile_normal":
            transformer = QuantileTransformer(
                output_distribution="normal", n_quantiles=min(len(y_clean), 500)
            )
        elif transform_method == "yeojohnson":
            transformer = PowerTransformer(method="yeo-johnson")
        elif transform_method == "log1p":
            transformer = FunctionTransformer(np.log1p, np.expm1)
        elif transform_method == "sqrt":
            transformer = FunctionTransformer(np.sqrt, lambda x: np.power(x, 2))
    model = (
        TransformedTargetRegressor(regressor=feature_pipeline, transformer=transformer)
        if transformer
        else feature_pipeline
    )

    # ------------------------------------------------------------
    # 7. Tuning de hiperparámetros
    # ------------------------------------------------------------
    # Crear el objeto scorer para sklearn
    from sklearn.metrics import make_scorer

    qsar_scorer = make_scorer(qsar_consensus_scorer, greater_is_better=True)

    if tune and param_grid:
        # Prefijo base según si hay transformador de target
        pref = "regressor__" if transformer else ""
        
        # 1. Mapear parámetros del regressor
        grid = {f"{pref}regressor__{k}": v for k, v in param_grid.items()}
        
        # 2. Agregar proporciones de RFE si corresponde
        if run_rfe:
            proporciones = [0.1, 0.25, 0.5, 0.8] # is this reasonable?
            # Calculamos N real basándonos en X_clean post-VarianceThreshold (estimado)
            n_features_options = [max(int(X_clean.shape[1] * p), 10) for p in proporciones]
            grid[f"{pref}rfe__n_features_to_select"] = n_features_options
        use_random_search = use_random_search or (len(grid) > 5)
        cv_value = 5 if use_cv else _get_no_cv_splitter(len(X_clean))
        if use_random_search:
            search = RandomizedSearchCV(
                model,
                param_distributions=grid,
                cv=cv_value,
                scoring=qsar_scorer,  # in QSAR we could use MAE as well
                n_jobs=n_jobs,
                verbose=(1 if verbose >= 2 else 0),
                n_iter=30,
                random_state=random_state,
            )
        else:
            search = GridSearchCV(
                model,
                param_grid=grid,
                cv=cv_value,
                scoring=qsar_scorer,
                n_jobs=n_jobs,
                verbose=(1 if verbose >= 2 else 0),
            )
        final_model = search
    else:
        final_model = model

    # ------------------------------------------------------------
    # 8. Entrenamiento
    # ------------------------------------------------------------
    if verbose >= 1:
        print(f"[train_qsar_model] Training {model_type} model...")
    t0 = time.perf_counter()
    final_model.fit(X_clean, y_clean)
    elapsed = time.perf_counter() - t0
    if verbose >= 1:
        print(f"[train_qsar_model] Done in {elapsed:.2f}s")
    if hasattr(final_model, "best_params_") and verbose >= 2:
        print("[train_qsar_model] Best params:", final_model.best_params_)

    return final_model


def _get_model_instance(model_type: str, **kwargs):
    """
    Create and return a model instance for the given model type.

    Args:
        model_type: Type of model to instantiate
        **kwargs: Additional parameters to pass to the model constructor

    Returns:
        Instantiated model object

    Example:
        model = _get_model_instance('xgboost', random_state=42)
    """
    model_type = model_type.lower()

    if model_type == "xgboost":
        from xgboost import XGBRegressor

        defaults = {"random_state": 42}
        defaults.update(kwargs)
        return XGBRegressor(**defaults)
    elif model_type == "lgbm":
        from lightgbm import LGBMRegressor

        defaults = {"random_state": 42, "verbose": -1}
        defaults.update(kwargs)
        return LGBMRegressor(**defaults)
    elif model_type == "catboost":
        from catboost import CatBoostRegressor

        defaults = {"random_seed": 42, "verbose": 0}
        defaults.update(kwargs)
        return CatBoostRegressor(**defaults)
    elif model_type == "random_forest":
        defaults = {"random_state": 42}
        defaults.update(kwargs)
        return RandomForestRegressor(**defaults)
    elif model_type == "svr":
        return SVR(**kwargs)
    elif model_type == "ridge":
        return Ridge(**kwargs)
    elif model_type == "lasso":
        return Lasso(**kwargs)
    elif model_type == "linear_regression":
        return LinearRegression(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_default_params(model_type: str) -> Dict[str, list]:
    """
    Get default hyperparameter grids for different models.

    Args:
        model_type: Type of model ('xgboost', 'svr', or 'lgbm')

    Returns:
        Dictionary of hyperparameter grids

    Example:
        grid = get_default_params("random_forest")
    """
    if model_type.lower() == "xgboost":
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1, 0.3],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        }
    elif model_type.lower() == "svr":
        return {
            "C": [0.1, 1.0, 10.0, 100.0],
            "gamma": ["scale", "auto"],
            "kernel": ["rbf", "linear"],
            "epsilon": [0.01, 0.1, 0.2],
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
            "border_count": [32, 64, 128],
        }
    elif model_type.lower() == "ridge":
        return {
            "alpha": [0.1, 1.0, 10.0, 100.0],
            "solver": ["auto", "svd", "cholesky", "lsqr", "sparse_cg"],
        }
    elif model_type.lower() == "lasso":
        return {
            "alpha": [0.1, 1.0, 10.0, 100.0],
            "selection": ["cyclic", "random"],
        }
    # adding a MLR model just for baseline
    elif model_type.lower() == "linear_regression":
        return {
            "fit_intercept": [True, False],
            "normalize": [True, False],
        }
    # Add more models as needed
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def _get_target_transformer(y: pd.Series) -> Any:
    """
    Select transformer based on skewness and presence of outliers.
    Implements Log1p for power data and Yeo-Johnson for skewed distributions.
    """
    from sklearn.preprocessing import (
        PowerTransformer,
        QuantileTransformer,
        FunctionTransformer,
    )
    import numpy as np

    y_clean = y.dropna()
    if y_clean.empty:
        return None

    s = skew(y_clean)
    k = kurtosis(y_clean)

    # Caso 1: Datos de amplio rango (común en toxicidad pLD50/pIC50)
    if y_clean.max() / (y_clean.min() + 1e-6) > 100:
        return FunctionTransformer(func=np.log1p, inverse_func=np.expm1)

    # Caso 2: Sesgo severo o colas pesadas
    if abs(s) > 0.75 or k > 3:
        return PowerTransformer(method="yeo-johnson")

    # Caso 3: Datasets grandes sin normalidad aparente
    if len(y_clean) > 500:
        return QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(len(y_clean), 500),
            random_state=42,
        )

    return None


def _get_param_grid(grid: Dict[str, list]) -> Dict[str, list]:
    """Genera prefijos para Pipeline -> TransformedTargetRegressor."""
    return {f"regressor__regressor__{k}": v for k, v in grid.items()}


def _get_no_cv_splitter(n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a single split that trains and scores on the full dataset."""
    indices = np.arange(n_samples)
    return [(indices, indices)]


def train_regression_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
    tune: bool = True,
    transformer: str | None = None,  # None, "auto", or explicit string
    fast: bool = False,
    use_cv: bool = True,
    verbose: bool = True,
    **kwargs,
) -> Any:
    """
    Train a regression model with optional hyperparameter tuning.

    Set use_cv=False to skip CV during tuning for faster iterations, and
    run cross_validate_model() afterwards for proper evaluation.
    """
    import time
    import numpy as np

    from sklearn.pipeline import Pipeline
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.preprocessing import (
        StandardScaler,
        RobustScaler,
        PowerTransformer,
        QuantileTransformer,
        FunctionTransformer,
    )
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.model_selection import GridSearchCV
    from scipy.stats import kurtosis

    # ------------------------------------------------------------------
    # 1. Limpieza NaN en target
    # ------------------------------------------------------------------
    if y_train.isnull().any():
        idx = y_train.dropna().index
        X_train = X_train.loc[idx]
        y_train = y_train.loc[idx]

    # ------------------------------------------------------------------
    # 2. Model configuration
    # ------------------------------------------------------------------
    configs = {
        "xgboost": {
            "cls": lambda: __import__("xgboost").XGBRegressor(
                n_jobs=-1, random_state=42, tree_method="hist"
            ),
            "scale": "none",
            "grid": {
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 300],
            },
        },
        "random_forest": {
            "cls": lambda: __import__(
                "sklearn.ensemble"
            ).ensemble.RandomForestRegressor(n_jobs=-1, random_state=42),
            "scale": "none",
            "grid": {
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 2, 4],
            },
        },
        "svr": {
            "cls": lambda: __import__("sklearn.svm").svm.SVR(cache_size=1000),
            "scale": "auto",
            "grid": {"C": [0.1, 1, 10], "epsilon": [0.01, 0.1]},
        },
        "ridge": {
            "cls": lambda: __import__("sklearn.linear_model").linear_model.Ridge(
                random_state=42
            ),
            "scale": "auto",
            "grid": {"alpha": [0.1, 1.0, 10.0]},
        },
        "lasso": {
            "cls": lambda: __import__("sklearn.linear_model").linear_model.Lasso(
                random_state=42, max_iter=5000
            ),
            "scale": "auto",
            "grid": {"alpha": [0.01, 0.1, 1.0, 10.0]},
        },
        "lgbm": {
            "cls": lambda: __import__("lightgbm").LGBMRegressor(
                n_jobs=-1, random_state=42
            ),
            "scale": "none",
            "grid": {
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 300],
            },
        },
        "catboost": {
            "cls": lambda: __import__("catboost").CatBoostRegressor(
                random_seed=42, verbose=0
            ),
            "scale": "none",
            "grid": {
                "depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "iterations": [100, 300],
            },
        },
    }

    if model_type not in configs:
        raise ValueError(f"Modelo {model_type} no soportado.")

    cfg = configs[model_type]

    # ------------------------------------------------------------------
    # 3. Feature pipeline (variance + scaling si corresponde)
    # ------------------------------------------------------------------
    selector = VarianceThreshold(threshold=0.01)
    X_v = selector.fit_transform(X_train)

    avg_kurt = np.mean([kurtosis(X_v[:, i]) for i in range(X_v.shape[1])])

    if cfg["scale"] == "auto":
        scaler = RobustScaler() if avg_kurt > 3.0 else StandardScaler()
        steps = [("var", selector), ("scaler", scaler)]
    else:
        scaler = None
        steps = [("var", selector)]

    base_estimator = cfg["cls"]().set_params(**kwargs)
    steps.append(("regressor", base_estimator))

    feature_pipeline = Pipeline(steps)

    # ------------------------------------------------------------------
    # 4. Target transformer (interno, sin helpers)
    # ------------------------------------------------------------------
    def build_target_transformer(kind, y):
        if kind is None:
            return None
        if kind == "log1p":
            return FunctionTransformer(np.log1p, inverse_func=np.expm1)
        if kind == "sqrt":
            return FunctionTransformer(np.sqrt, inverse_func=lambda x: x**2)
        if kind == "yeojohnson":
            return PowerTransformer(method="yeo-johnson", standardize=True)
        if kind == "quantile_uniform":
            return QuantileTransformer(
                output_distribution="uniform",
                n_quantiles=min(len(y), 1000),
                random_state=42,
            )
        if kind == "quantile_normal":
            return QuantileTransformer(
                output_distribution="normal",
                n_quantiles=min(len(y), 1000),
                random_state=42,
            )
        raise ValueError(f"Transformer '{kind}' no soportado")

    if transformer == "auto":
        skew = y_train.skew()
        if abs(skew) > 0.75:
            target_transformer = PowerTransformer(
                method="yeo-johnson", standardize=True
            )
        elif len(y_train) > 500:
            target_transformer = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=min(len(y_train), 1000),
                random_state=42,
            )
        else:
            target_transformer = None
    else:
        target_transformer = build_target_transformer(transformer, y_train)

    if target_transformer is not None:
        model = TransformedTargetRegressor(
            regressor=feature_pipeline,
            transformer=target_transformer,
        )
    else:
        model = feature_pipeline

    # ------------------------------------------------------------------
    # 5. GridSearch (param names correctos)
    # ------------------------------------------------------------------
    if tune and cfg["grid"]:
        if isinstance(model, TransformedTargetRegressor):
            param_grid = {
                f"regressor__regressor__{k}": v for k, v in cfg["grid"].items()
            }
        else:
            param_grid = {f"regressor__{k}": v for k, v in cfg["grid"].items()}

        cv_value = 5 if use_cv else _get_no_cv_splitter(len(X_train))
        cv_model = GridSearchCV(
            model,
            param_grid=param_grid,
            cv=cv_value,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
    else:
        cv_model = model

    # ------------------------------------------------------------------
    # 6. Fit
    # ------------------------------------------------------------------
    start = time.perf_counter()
    cv_model.fit(X_train, y_train)

    if verbose:
        print(
            f"--- {model_type.upper()} | "
            f"Time: {time.perf_counter() - start:.2f}s | "
            f"Scaler: {scaler.__class__.__name__ if scaler else 'None'} | "
            f"Target: {transformer} ---"
        )

    return cv_model


# Legacy alias for backward compatibility
def train_model(*args, **kwargs):
    """
    Legacy function name. Use train_regression_model() instead.

    This function is maintained for backward compatibility only.
    """
    return train_regression_model(*args, **kwargs)


def grid_search_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
    param_grid: Dict[str, list] = None,
    cv: int = 5,
    use_cv: bool = True,
    scoring: str = "neg_mean_absolute_error",
    n_jobs: int = -1,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Perform grid search with cross-validation.

    Args:
        X_train: Training features
        y_train: Training target
        model_type: Type of model ('xgboost', 'svr', or 'lgbm')
        param_grid: Hyperparameter grid (uses defaults if None)
        cv: Number of cross-validation folds
        use_cv: Whether to use CV during tuning (False uses a single full-data split)
        scoring: Scoring metric
        n_jobs: Number of parallel jobs

    Returns:
        Tuple of (best model, best parameters)

    Example:
        model, params = grid_search_cv(X_train, y_train, model_type="svr")

    Note:
        Set use_cv=False to skip CV during tuning for faster iterations, and
        run cross_validate_model() afterwards for proper evaluation.
    """
    # Get base model using unified function
    base_model = _get_model_instance(model_type)

    # Use default param grid if not provided
    if param_grid is None:
        param_grid = get_default_params(model_type)

    # what if param_grid is empty?
    if not param_grid:
        raise ValueError(
            "Parameter grid is empty. Please provide valid hyperparameters for grid search."
        )

    # what if MLR? no hyperparameters to tune and no need for grid search, but
    # i can make an LOO CV instead
    if model_type.lower() == "linear_regression":
        from sklearn.model_selection import LeaveOneOut

        loo = LeaveOneOut()
        scores = cross_val_score(
            base_model, X_train, y_train, cv=loo, scoring=scoring, n_jobs=n_jobs
        )

        base_model.fit(X_train, y_train)

        print(f"\nLOO CV scores for {model_type}:")
        print(f"  Mean: {-scores.mean():.4f}")
        print(f"  Std: {scores.std():.4f}")
        return base_model, {}

    else:
        # Perform grid search
        cv_value = cv if use_cv else _get_no_cv_splitter(len(X_train))
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv_value,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1,
        )

        grid_search.fit(X_train, y_train)

        print(f"\nBest parameters for {model_type}:")
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"Best CV score: {-grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_


def cross_validate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv=5,  # KFold(n_splits=5, shuffle=True, random_state=42) is also allowed and means 5-fold CV with shuffling
    kfold_shuffle: bool = True,
    return_train_score: bool = True,
    verbose: int = 1,
    return_estimator: bool = True,
) -> Dict[str, pd.DataFrame]:
    import numpy as np
    import pandas as pd
    import time

    # 1. Diccionario corregido para compatibilidad
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": "neg_mean_absolute_percentage_error",
        "explained_variance": "explained_variance",
    }

    start_time = time.time()

    # if the cv is an integer, create a KFold with shuffling if specified
    from sklearn.model_selection import KFold, cross_validate

    if isinstance(cv, int):
        cv = KFold(n_splits=cv, shuffle=kfold_shuffle, random_state=42)

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=return_train_score,
        return_estimator=True,
        verbose=verbose,
        pre_dispatch="2*n_jobs",
    )

    results = {}
    metrics = list(scoring.keys())

    time_elapsed = time.time() - start_time
    print(f"\nCross-validation {cv} completed in {time_elapsed:.2f} seconds.\n")

    for metric in metrics:
        # 2. Lógica de signo mejorada
        # Invertimos si empieza con 'neg_' O si es RMSE/MAE/MAPE/MaxError para visualización
        should_invert = metric.startswith("neg_")

        test_scores = (
            -cv_results[f"test_{metric}"]
            if should_invert
            else cv_results[f"test_{metric}"]
        )
        train_scores = (
            -cv_results[f"train_{metric}"]
            if should_invert
            else cv_results[f"train_{metric}"]
        )

        n_folds = cv.get_n_splits() if hasattr(cv, "get_n_splits") else cv

        df_metric = pd.DataFrame(
            {
                "fold": range(1, n_folds + 1),
                "train_score": train_scores,
                "test_score": test_scores,
            }
        )
        # Limpiamos el nombre de la métrica para el diccionario final
        clean_name = metric.replace("neg_", "")
        results[clean_name] = df_metric

    # RESUMEN COMPLETO
    print(f"CV COMPLETO ({cv}-fold) - {type(model).__name__}")

    summary = pd.DataFrame(
        {
            "Metric": ["R²", "RMSE", "MAE", "MAPE(%)", "Expl.Var"],
            "Test_Mean": [
                results["r2"]["test_score"].mean(),
                results["rmse"]["test_score"].mean(),
                results["mae"]["test_score"].mean(),
                results["mape"]["test_score"].mean() * 100,
                results["explained_variance"]["test_score"].mean(),
            ],
            "Test_Std": [
                results["r2"]["test_score"].std(),
                results["rmse"]["test_score"].std(),
                results["mae"]["test_score"].std(),
                results["mape"]["test_score"].std() * 100,
                results["explained_variance"]["test_score"].std(),
            ],
            "Train_Mean": [
                results["r2"]["train_score"].mean(),
                results["rmse"]["train_score"].mean(),
                results["mae"]["train_score"].mean(),
                results["mape"]["train_score"].mean() * 100,
                results["explained_variance"]["train_score"].mean(),
            ],
            "Overfitting(Gap)": [
                results["r2"]["train_score"].mean()
                - results["r2"]["test_score"].mean(),
                "-",
                "-",
                "-",
                "-",
            ],
        }
    )

    # print(summary.to_string(index=False))

    # QSAR-specific metrics
    print("QSAR Quality Metrics:")
    print(f"  Q² (CV R²): {results['r2']['test_score'].mean():.4f}")
    print(f"  RMSE_CV: {results['rmse']['test_score'].mean():.4f}")
    print(f"  Overfitting gap (R²_train - Q²): {summary['Overfitting(Gap)'][0]:.4f}")
    

    return {
        "summary": summary,
        "detailed": results,
        "cv_objects": cv_results,  # Raw sklearn output
    }


def optimize_in_memory(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    cv: int = 5,
    use_cv: bool = True,
    scoring: str = "neg_mean_absolute_error",
    param_grid: Dict = None,
    verbose: bool = True,
    n_jobs: int = -1,
) -> Tuple[Any, Dict]:
    """
    Optimize a model ALREADY in memory using GridSearchCV.

    Compatible with Pipeline, TransformedTargetRegressor and direct estimators.

    Args:
        model: Pretrained model object (can be Pipeline, TTR, etc.)
        X_train, y_train: Training data
        model_type: Type for param grid defaults ('xgboost', 'random_forest', etc.)
        cv: Number of folds for cross-validation
        use_cv: Whether to use CV during tuning (False uses a single full-data split)
        scoring: Scoring metric for optimization
        param_grid: Optional custom parameter grid
        verbose: Whether to print progress

    Returns:
        (optimized_model, best_params)

    Note:
        Set use_cv=False to skip CV during tuning for faster iterations, and
        run cross_validate_model() afterwards for proper evaluation.
    """

    from typing import Any, Dict, Tuple
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor
    import numpy as np

    print(f"\n🔍 Optimizing in-memory model ({model_type}) with GridSearchCV...")

    # ===============================================================
    # 1. Desempaquetar el modelo hasta el estimador base
    # ===============================================================
    base_model = model
    if hasattr(model, "best_estimator_"):
        base_model = model.best_estimator_
    if isinstance(base_model, TransformedTargetRegressor):
        base_model = base_model.regressor_
    if isinstance(base_model, Pipeline):
        if "regressor" in base_model.named_steps:
            base_model = base_model.named_steps["regressor"]

    # ===============================================================
    # 2. Obtener la grilla de parámetros (si no se pasa)
    # ===============================================================
    if param_grid is None:
        param_grid = get_default_params(model_type)
        if verbose:
            print(f"[optimize_in_memory] Using default param grid for {model_type}")
    else:
        if verbose:
            print(
                f"[optimize_in_memory] Using custom param grid ({len(param_grid)} params)"
            )

    # ===============================================================
    # 3. Preparar grilla con prefijo si es Pipeline
    # ===============================================================
    if isinstance(model, Pipeline):
        param_grid = {f"regressor__{k}": v for k, v in param_grid.items()}
    elif isinstance(model, TransformedTargetRegressor):
        param_grid = {f"regressor__regressor__{k}": v for k, v in param_grid.items()}

    # ===============================================================
    # 4. Ejecutar GridSearchCV
    # ===============================================================
    cv_value = cv if use_cv else _get_no_cv_splitter(len(X_train))
    grid = GridSearchCV(
        model,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv_value,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
        return_train_score=True,
    )

    grid.fit(X_train, y_train)

    best_params = grid.best_params_
    best_score = grid.best_score_

    if verbose:
        print("\nOptimization complete.")
        print(f"  Best CV score ({scoring}): {best_score:.4f}")
        print(f"  Best params: {best_params}")

    return grid, best_params


def optimize_model(
    model_input: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    model_path: str = None,
    cv: int = 5,
    n_jobs: int = -1,
) -> Tuple[Any, Dict]:
    """
    Optimize model from file OR memory.

    Example:
        model_opt, params = optimize_model(model, X_train, y_train, "xgboost")
    """
    if model_path:  # Load from file
        import pickle
        import joblib

        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
        except (pickle.UnpicklingError, EOFError, AttributeError):
            # Fallback to joblib if pickle fails
            model = joblib.load(model_path)
        print(f"Modelo cargado: {model_path}")
    else:  # Usar de memoria
        model = model_input
        print(f"Modelo en memoria: {type(model).__name__}")

    # Optimizar
    return optimize_in_memory(model, X_train, y_train, model_type, cv, n_jobs=n_jobs)


def save_experiment(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: Any = None,
    cv_results: Dict = None,
    ad_flags: pd.DataFrame = None,
    thresholds: Dict = None,
    feature_names: list = None,
    output_dir: str = "experiment_complete",
    experiment_name: str = None,
    compress: bool = False,
) -> Dict[str, str]:
    """
    Save EVERYTHING to reconstruct complete QSAR experiment.

    Includes: model, data, scaler, CV, AD, metadata.

    TODO: Add ONNX export for deployment in production environments
    TODO: Add automatic report generation (PDF/HTML) with metrics and plots
    TODO: Consider storing feature importance rankings for interpretability

    Args:
        model: Trained model
        X_train, X_test, y_train, y_test: Complete datasets
        scaler: Scaler used (StandardScaler, etc.)
        cv_results: Results from cross_validate_model_complete()
        ad_flags, thresholds: Applicability Domain
        feature_names: List of feature names
        output_dir: Output directory

    Returns:
        Dict with paths of saved files

    Example:
        saved = save_experiment(
            model, X_train, X_test, y_train, y_test, experiment_name="exp_v1"
        )
    """
    # Crear carpeta con timestamp
    if experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"qsar_experiment_{timestamp}"

    full_path = os.path.join(output_dir, experiment_name)
    os.makedirs(full_path, exist_ok=True)

    saved_files = {}

    # 1. MODELO
    model_path = os.path.join(full_path, "model.pkl")
    joblib.dump(model, model_path)
    saved_files["model"] = model_path

    # 2. DATOS (CSVs para fácil inspección)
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

    # 3. SCALER
    if scaler is not None:
        scaler_path = os.path.join(full_path, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        saved_files["scaler"] = scaler_path

    # 4. CROSS-VALIDATION RESULTS
    if cv_results is not None:
        cv_path = os.path.join(full_path, "cv_results.pkl")
        with open(cv_path, "wb") as f:
            pickle.dump(cv_results, f)
        saved_files["cv_results"] = cv_path

    # 5. APPLICABILITY DOMAIN
    if ad_flags is not None:
        ad_flags.to_csv(os.path.join(full_path, "ad_flags.csv"), index=False)
        saved_files["ad_flags"] = f"{full_path}/ad_flags.csv"

    if thresholds is not None:
        thresholds_path = os.path.join(full_path, "thresholds.pkl")
        with open(thresholds_path, "wb") as f:
            pickle.dump(thresholds, f)
        saved_files["thresholds"] = thresholds_path

    # 6. METADATA (enhanced with versions and params)
    # Extract model parameters if available
    model_params = {}
    if hasattr(model, "get_params"):
        try:
            model_params = model.get_params()
        except (AttributeError, TypeError, ValueError):
            # Some models may not support get_params properly
            pass

    # Get best params if GridSearchCV
    if hasattr(model, "best_params_"):
        model_params["best_params"] = model.best_params_

    metadata = {
        "experiment_name": experiment_name,
        "model_type": type(model).__name__,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features_selected": X_train.columns.tolist(),
        "timestamp": datetime.now().isoformat(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "random_state": 42,  # default used throughout
        "model_params": model_params,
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

    # REPORTE
    print(f"EXPERIMENTO COMPLETO guardado en: {full_path}")
    print(f"Archivos: {len(saved_files)}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    return saved_files


# =======================
# ==== Load experiment ====
# =======================


def load_experiment(experiment_path: str, print_info: bool = False) -> Dict[str, Any]:
    """
    Load complete experiment for reproduction.
    Args:
        experiment_path: Folder of saved experiment
        print_info: If True, print summary of loaded experiment

    Returns:
        Dict with model, data, scaler, CV, AD, etc.

    Example
        loaded = load_experiment('experiment_complete/permeability_model_v1')


    """
    import json

    # Read metadata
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

    # Scaler si existe
    if "scaler" in metadata["saved_files"]:
        loaded["scaler"] = joblib.load(metadata["saved_files"]["scaler"])

    # CV results si existe
    if "cv_results" in metadata["saved_files"]:
        with open(metadata["saved_files"]["cv_results"], "rb") as f:
            loaded["cv_results"] = pickle.load(f)

    # AD si existe
    ad_path = os.path.join(experiment_path, "ad_flags.csv")
    if os.path.exists(ad_path):
        loaded["ad_flags"] = pd.read_csv(ad_path)

    if "thresholds" in metadata["saved_files"]:
        with open(metadata["saved_files"]["thresholds"], "rb") as f:
            loaded["thresholds"] = pickle.load(f)

    if print_info:
        print(f"✅ Experimento cargado: {metadata['experiment_name']}")
        print(f"📊 {metadata['n_train']} train, {metadata['n_test']} test samples")

    print(f"Modelo: {type(loaded['model']).__name__}")

    return loaded


"""
saved_files = save_experiment(
    model=opt_model,
    X_train=train_clean, X_test=test_clean,
    y_train=y_train_full, y_test=y_test_full,
    scaler=scaler_pca,  # Tu scaler
    cv_results=cv_results,
    ad_flags=ad_flags,
    thresholds=thresholds,
    experiment_name='permeability_model_v1'
)

# 2. CARGAR semanas después
loaded_experiment = load_complete_experiment('experiment_complete/permeability_model_v1')

# 3. Usar inmediatamente
model_loaded = loaded_experiment['model']
y_pred = model_loaded.predict(loaded_experiment['X_test'])
"""


# =======================
# ==== Multi-model training and ensemble ====
# =======================


def train_multiple_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_types: Optional[List[str]] = None,
    tune: bool = True,
    transform_target: bool = True,
    transform_method: Optional[str] = None,
    run_rfe: bool = False,
    random_state: int = 42,
    verbose: bool = True,
    **kwargs,
) -> Dict[str, Any]:
    """
    Train multiple QSAR models sequentially and return all trained models.

    This function trains one model after another using the existing train_qsar_model
    function. Each model is trained independently on the same data.

    Args:
        X_train: Feature matrix (pandas DataFrame)
        y_train: Target variable (pandas Series)
        model_types: List of model types to train. If None, trains default set
                    ['xgboost', 'random_forest', 'lasso', 'lgbm']
        tune: If True, perform GridSearchCV hyperparameter tuning for each model
        transform_target: If True, apply target transformation
        transform_method: Method for target transformation ('quantile_uniform',
                         'quantile_normal', 'yeojohnson', 'log1p', 'sqrt', None)
        run_rfe: If True, apply Recursive Feature Elimination before training
        random_state: Random seed for reproducibility
        verbose: If True, print progress information (default: True)
        **kwargs: Additional parameters passed to train_qsar_model

    Returns:
        Dictionary with model_type as keys and trained models as values

    Example:
        >>> models = train_multiple_models(
        ...     X_train, y_train,
        ...     model_types=['xgboost', 'random_forest', 'lasso'],
        ...     tune=True
        ... )
        >>> xgb_model = models['xgboost']
        >>> rf_model = models['random_forest']
    """
    if model_types is None:
        model_types = ["xgboost", "random_forest", "lasso", "lgbm"]

    trained_models = {}

    if verbose:
        print(
            f"[train_multiple_models] Training {len(model_types)} models sequentially..."
        )
        print(f"[train_multiple_models] Models to train: {', '.join(model_types)}")
        print(f"{'=' * 70}")

    for i, model_type in enumerate(model_types, 1):
        if verbose:
            print(f"\n[{i}/{len(model_types)}] Training {model_type.upper()}...")
            print(f"{'-' * 70}")

        try:
            model = train_qsar_model(
                X=X_train,
                y=y_train,
                model_type=model_type,
                run_rfe=run_rfe,
                transform_target=transform_target,
                transform_method=transform_method,
                tune=tune,
                random_state=random_state,
                verbose=verbose,
                **kwargs,
            )

            trained_models[model_type] = model
            if verbose:
                print(
                    f"[train_multiple_models] [OK] {model_type.upper()} training completed successfully"
                )

        except Exception as e:
            if verbose:
                print(
                    f"[train_multiple_models] [ERROR] Error training {model_type}: {str(e)}"
                )
                print(
                    f"[train_multiple_models] Skipping {model_type} and continuing with next model"
                )
            continue

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"[train_multiple_models] Training complete!")
        print(
            f"[train_multiple_models] Successfully trained {len(trained_models)}/{len(model_types)} models"
        )
        print(f"[train_multiple_models] Models: {', '.join(trained_models.keys())}")

    return trained_models


def create_ensemble(
    models: Dict[str, Any], model_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Create an ensemble from a dictionary of trained models.

    This function allows selecting specific models from a collection of trained
    models to create an ensemble. If no specific models are selected, all
    models in the dictionary are used.

    Args:
        models: Dictionary with model names as keys and trained models as values
        model_names: List of model names to include in the ensemble. If None,
                    all models in the dictionary are included

    Returns:
        Dictionary containing:
        - 'models': Dictionary of selected models
        - 'model_names': List of model names in the ensemble
        - 'n_models': Number of models in the ensemble

    Example:
        >>> all_models = train_multiple_models(X_train, y_train)
        >>> ensemble = create_ensemble(all_models, model_names=['xgboost', 'random_forest'])
        >>> print(f"Ensemble has {ensemble['n_models']} models")
    """
    if model_names is None:
        model_names = list(models.keys())

    selected_models = {}

    for name in model_names:
        if name not in models:
            print(
                f"[create_ensemble] Warning: Model '{name}' not found in models dictionary. Skipping."
            )
            continue
        selected_models[name] = models[name]

    if not selected_models:
        raise ValueError("No valid models selected for ensemble. Check model names.")

    ensemble = {
        "models": selected_models,
        "model_names": list(selected_models.keys()),
        "n_models": len(selected_models),
    }

    print(f"[create_ensemble] Ensemble created with {ensemble['n_models']} models:")
    for name in ensemble["model_names"]:
        print(f"  - {name}")

    return ensemble


def ensemble_predict_with_interval(
    ensemble: Dict[str, Any],
    X: pd.DataFrame,
    confidence: float = 0.95,
    aggregation: str = "mean",
) -> Dict[str, np.ndarray]:
    """
    Make predictions using an ensemble of models and compute prediction intervals.

    This function generates predictions from each model in the ensemble and
    combines them to produce a final prediction with confidence intervals.
    The interval represents the uncertainty across different models.

    Note: Prediction intervals are calculated using a normal approximation based
    on the standard deviation of predictions across models. This is appropriate
    when models produce reasonably consistent predictions. For highly divergent
    models, the actual coverage may differ from the nominal confidence level.

    Args:
        ensemble: Ensemble dictionary created by create_ensemble()
        X: Feature matrix for prediction (pandas DataFrame)
        confidence: Confidence level for prediction interval (default: 0.95)
        aggregation: Method to aggregate predictions ('mean' or 'median')

    Returns:
        Dictionary containing:
        - 'predictions': Final aggregated predictions
        - 'lower_bound': Lower bound of prediction interval
        - 'upper_bound': Upper bound of prediction interval
        - 'std': Standard deviation across models
        - 'individual_predictions': Dictionary with predictions from each model

    Example:
        >>> ensemble = create_ensemble(models, model_names=['xgboost', 'random_forest'])
        >>> results = ensemble_predict_with_interval(ensemble, X_test, confidence=0.95)
        >>> y_pred = results['predictions']
        >>> lower = results['lower_bound']
        >>> upper = results['upper_bound']
        >>> print(f"Prediction: {y_pred[0]:.2f} [{lower[0]:.2f}, {upper[0]:.2f}]")
    """
    if "models" not in ensemble:
        raise ValueError(
            "Invalid ensemble dictionary. Use create_ensemble() to create a valid ensemble."
        )

    models = ensemble["models"]
    model_names = ensemble["model_names"]

    print(f"[ensemble_predict] Generating predictions from {len(models)} models...")

    # Collect predictions from each model
    individual_predictions = {}
    predictions_array = []

    for name in model_names:
        model = models[name]
        try:
            y_pred = model.predict(X)
            individual_predictions[name] = y_pred
            predictions_array.append(y_pred)
            print(f"[ensemble_predict]   [OK] {name}: {len(y_pred)} predictions")
        except Exception as e:
            print(f"[ensemble_predict]   [ERROR] Error with {name}: {str(e)}")
            continue

    if not predictions_array:
        raise ValueError("No successful predictions from any model in the ensemble.")

    # Convert to numpy array for easier manipulation (shape: n_models x n_samples)
    predictions_array = np.array(predictions_array)

    # Aggregate predictions
    if aggregation == "mean":
        final_predictions = np.mean(predictions_array, axis=0)
    elif aggregation == "median":
        final_predictions = np.median(predictions_array, axis=0)
    else:
        raise ValueError(
            f"Unknown aggregation method: {aggregation}. Use 'mean' or 'median'."
        )

    # Calculate standard deviation across models
    std_predictions = np.std(predictions_array, axis=0)

    # Calculate prediction intervals using normal approximation
    z_score = norm.ppf((1 + confidence) / 2)
    margin = z_score * std_predictions

    lower_bound = final_predictions - margin
    upper_bound = final_predictions + margin

    print(f"[ensemble_predict] Aggregation: {aggregation}")
    print(f"[ensemble_predict] Confidence level: {confidence * 100}%")
    print(
        f"[ensemble_predict] Mean std across predictions: {np.mean(std_predictions):.4f}"
    )

    return {
        "predictions": final_predictions,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "std": std_predictions,
        "individual_predictions": individual_predictions,
    }


# ============================================================
# Classification Training Functions
# ============================================================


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
        elif hasattr(model, "classes_"):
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


def train_classification_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",
    run_rfe: bool = False,
    tune: bool = True,
    random_state: int = 42,
) -> Any:
    """
    Train a classifier with preprocessing and hyperparameter tuning option.

    Parameters:
    - X: feature matrix (pandas.DataFrame).
    - y: target variable (pandas.Series) with binary or multiclass labels.
    - model_type: one of 'xgboost', 'random_forest', 'logistic', 'svc', 'lgbm'.
    - run_rfe: if True, apply RFE before training.
    - tune: if True, use GridSearchCV for hyperparameter tuning.
    - random_state: seed for reproducibility.

    Returns:
    - Fitted model: GridSearchCV if tune=True and param_grid exists, otherwise fitted Pipeline.
    """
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
        raise ValueError(
            "No hay muestras con valores válidos en X o y después de eliminar NaNs."
        )

    # 2) Comprobar al menos dos clases
    unique_labels = pd.unique(y_clean)
    if unique_labels.size < 2:
        raise ValueError(
            "y debe contener al menos dos clases para entrenar un clasificador."
        )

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
        raise ValueError(
            "Se requieren al menos dos clases distintas después del encoding."
        )

    # 4) Selección del escalador por kurtosis (si aplica)
    avg_kurt = X_clean.apply(lambda col: col.kurt()).mean()
    scaler = RobustScaler() if avg_kurt > 3 else StandardScaler()

    # 5) Definición del estimador base y grilla de parámetros
    mtype = model_type.lower()
    if mtype == "xgboost":
        base_estimator = XGBClassifier(
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="logloss",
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
        base_estimator = SVC(
            cache_size=1000, probability=True, random_state=random_state
        )
        param_grid = {
            "C": [0.1, 1.0, 10.0],
            "gamma": ["scale", "auto"],
            "kernel": ["rbf"],
        }
    elif mtype == "lgbm":
        base_estimator = LGBMClassifier(
            random_state=random_state, n_jobs=-1, verbose=-1
        )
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
        rfe = RFE(
            estimator=rfe_estimator, n_features_to_select=n_features_to_select, step=0.1
        )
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

    # 9) Fit using encoded labels
    start_time = time.perf_counter()
    cv_model.fit(X_clean, y_for_fit)
    _ = time.perf_counter() - start_time  # time measured but not printed

    # 10) Wrap the model with ClassifierWithLabelEncoder for automatic label handling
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
    y_train_values = y_train.values if hasattr(y_train, "values") else y_train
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
    wrapped_model = ClassifierWithLabelEncoder(
        grid_search.best_estimator_, label_encoder
    )

    return wrapped_model, grid_search.best_params_


def cross_validate_classification(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    return_train_score: bool = True,
    random_state: int = 42,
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
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_validate
    from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder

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

    # Determine if binary or multiclass
    n_classes = len(np.unique(y_encoded))

    if n_classes == 2:
        # Binary classification
        scoring = {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }
    else:
        # Multiclass classification - use weighted average
        scoring = {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "precision": make_scorer(
                precision_score, average="weighted", zero_division=0
            ),
            "recall": make_scorer(recall_score, average="weighted", zero_division=0),
            "f1": make_scorer(f1_score, average="weighted", zero_division=0),
            "roc_auc": "roc_auc_ovr_weighted",
        }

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

        df_metric = pd.DataFrame(
            {
                "fold": range(1, cv + 1),
                "train_score": train_scores,
                "test_score": test_scores,
            }
        )
        results[metric] = df_metric

    # Summary
    print(f"{'=' * 60}")
    print(f"CV CLASSIFICATION ({cv}-fold) - {type(model).__name__}")
    print(f"N_Classes: {n_classes} ({'Binary' if n_classes == 2 else 'Multiclass'})")
    print(f"{'=' * 60}")

    summary = pd.DataFrame(
        {
            "Metric": [
                "Accuracy",
                "Balanced_Acc",
                "Precision",
                "Recall",
                "F1",
                "ROC_AUC",
            ],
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
                results["accuracy"]["train_score"].mean()
                - results["accuracy"]["test_score"].mean(),
                results["balanced_accuracy"]["train_score"].mean()
                - results["balanced_accuracy"]["test_score"].mean(),
                results["precision"]["train_score"].mean()
                - results["precision"]["test_score"].mean(),
                results["recall"]["train_score"].mean()
                - results["recall"]["test_score"].mean(),
                results["f1"]["train_score"].mean()
                - results["f1"]["test_score"].mean(),
                results["roc_auc"]["train_score"].mean()
                - results["roc_auc"]["test_score"].mean(),
            ],
        }
    )

    print(summary.to_string(index=False))

    # Additional info for multiclass
    if n_classes > 2:
        print(
            f"\nNote: Precision, Recall, and F1 use 'weighted' average for multiclass"
        )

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

    # 5. Metadata (enhanced with versions)
    # Extract model parameters
    model_params = {}
    if hasattr(model, "get_params"):
        try:
            model_params = model.get_params()
        except (AttributeError, TypeError, ValueError):
            # Some models may not support get_params properly
            pass

    if hasattr(model, "best_params_"):
        model_params["best_params"] = model.best_params_

    metadata = {
        "experiment_name": experiment_name,
        "model_type": type(model).__name__,
        "n_features": X_train.shape[1],
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features_selected": X_train.columns.tolist(),
        "timestamp": datetime.now().isoformat(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "random_state": 42,
        "model_params": model_params,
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


def load_classification_experiment(
    experiment_path: str, print_info: bool = False
) -> Dict[str, Any]:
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
        print(f"Classification experiment loaded: {metadata['experiment_name']}")
        print(f"{metadata['n_train']} train, {metadata['n_test']} test samples")
        print(f"Model: {type(loaded['model']).__name__}")

    return loaded
