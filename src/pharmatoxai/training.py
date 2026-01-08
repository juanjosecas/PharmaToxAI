"""
Model training utilities with GridSearch and cross-validation.

This module provides training functions for both regression and classification tasks.
Supports multiple models out-of-the-box with sensible defaults.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
import time
import pickle
import joblib
import os
import sklearn
from datetime import datetime
from scipy.stats import norm

from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    explained_variance_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
)
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    ExtraTreesRegressor,
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier,
)
from sklearn.linear_model import Ridge, Lasso, LinearRegression, LogisticRegression, ElasticNet
from scipy.stats import skew, kurtosis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    QuantileTransformer,
    PowerTransformer,
    FunctionTransformer,
    LabelEncoder,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV


# ============================================================
# Helper functions for lazy imports of optional dependencies
# ============================================================

def _get_xgboost_regressor():
    """Lazy import XGBoost regressor to handle optional dependency."""
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, tree_method="hist")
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
            n_estimators=100, random_state=42, n_jobs=-1, tree_method="hist", eval_metric="logloss"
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


# ============================================================
# Model Registry: supported models with default configs
# ============================================================

# TODO: Add HistGradientBoosting variants when large datasets (>10k samples)
# TODO: Consider adding stacking/voting ensembles for production models

def get_regression_model_registry() -> Dict[str, Dict[str, Any]]:
    """
    Registry of supported regression models with default configs.
    
    Each model has:
    - factory: callable that returns model instance
    - needs_scaling: whether features need preprocessing
    - param_grid: default hyperparameters for tuning
    - notes: computational cost or special considerations
    
    Returns:
        Dictionary mapping model names to their configurations
    """
    return {
        "random_forest": {
            "factory": lambda: RandomForestRegressor(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            "needs_scaling": False,
            "param_grid": {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 2, 4],
            },
            "notes": "Fast, good baseline, handles non-linear relationships",
        },
        "extra_trees": {
            "factory": lambda: ExtraTreesRegressor(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            "needs_scaling": False,
            "param_grid": {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 2, 4],
            },
            "notes": "Similar to RF but faster, more randomness",
        },
        "gradient_boosting": {
            "factory": lambda: GradientBoostingRegressor(
                n_estimators=100, random_state=42
            ),
            "needs_scaling": False,
            "param_grid": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            },
            "notes": "Sequential boosting, no parallelization, slower but often best performance",
        },
        "xgboost": {
            "factory": _get_xgboost_regressor,
            "needs_scaling": False,
            "param_grid": {
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 300],
                "subsample": [0.8, 1.0],
            },
            "notes": "Fast gradient boosting with parallelization, industry standard",
        },
        "lightgbm": {
            "factory": _get_lightgbm_regressor,
            "needs_scaling": False,
            "param_grid": {
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 300],
                "subsample": [0.8, 1.0],
            },
            "notes": "Very fast gradient boosting, memory efficient, good for large datasets",
        },
        "elasticnet": {
            "factory": lambda: ElasticNet(
                random_state=42, max_iter=5000
            ),
            "needs_scaling": True,
            "param_grid": {
                "alpha": [0.01, 0.1, 1.0, 10.0],
                "l1_ratio": [0.1, 0.5, 0.9],
            },
            "notes": "Linear model with L1+L2 regularization, interpretable, fast",
        },
        "svr": {
            "factory": lambda: SVR(cache_size=1000),
            "needs_scaling": True,
            "param_grid": {
                "C": [0.1, 1.0, 10.0],
                "epsilon": [0.01, 0.1],
                "kernel": ["rbf"],
            },
            "notes": "Support Vector Regression, SLOW on large datasets (>5k samples), needs scaling",
        },
        # Legacy aliases kept for backward compatibility
        "lasso": {
            "factory": lambda: Lasso(random_state=42, max_iter=5000),
            "needs_scaling": True,
            "param_grid": {"alpha": [0.01, 0.1, 1.0, 10.0]},
            "notes": "Linear model with L1 regularization, interpretable, feature selection",
        },
        "ridge": {
            "factory": lambda: Ridge(random_state=42),
            "needs_scaling": True,
            "param_grid": {"alpha": [0.1, 1.0, 10.0]},
            "notes": "Linear model with L2 regularization, fast baseline",
        },
    }
    # TODO: Add automated hyperparameter optimization with Optuna for production models
    # TODO: Consider adding neural network models (MLPRegressor) for complex non-linear relationships
    # TODO: Add support for multi-output regression (predicting multiple endpoints simultaneously)


def get_classification_model_registry() -> Dict[str, Dict[str, Any]]:
    """
    Registry of supported classification models with default configs.
    
    Returns:
        Dictionary mapping model names to their configurations
    """
    return {
        "random_forest": {
            "factory": lambda: RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            "needs_scaling": False,
            "param_grid": {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 2, 4],
            },
            "notes": "Fast, good baseline, handles imbalanced classes well",
        },
        "extra_trees": {
            "factory": lambda: ExtraTreesClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            "needs_scaling": False,
            "param_grid": {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 2, 4],
            },
            "notes": "Similar to RF but faster training",
        },
        "gradient_boosting": {
            "factory": lambda: GradientBoostingClassifier(
                n_estimators=100, random_state=42
            ),
            "needs_scaling": False,
            "param_grid": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            },
            "notes": "Sequential boosting, slower but often best performance",
        },
        "xgboost": {
            "factory": _get_xgboost_classifier,
            "needs_scaling": False,
            "param_grid": {
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 300],
                "subsample": [0.8, 1.0],
            },
            "notes": "Fast gradient boosting, handles imbalanced classes",
        },
        "lightgbm": {
            "factory": _get_lightgbm_classifier,
            "needs_scaling": False,
            "param_grid": {
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 300],
                "subsample": [0.8, 1.0],
            },
            "notes": "Very fast, memory efficient",
        },
        "logistic": {
            "factory": lambda: LogisticRegression(
                random_state=42, max_iter=5000
            ),
            "needs_scaling": True,
            "param_grid": {
                "C": [0.01, 0.1, 1.0, 10.0],
                "penalty": ["l2"],
            },
            "notes": "Interpretable baseline, fast, provides probabilities",
        },
        "svc": {
            "factory": lambda: SVC(
                cache_size=1000, probability=True, random_state=42
            ),
            "needs_scaling": True,
            "param_grid": {
                "C": [0.1, 1.0, 10.0],
                "gamma": ["scale", "auto"],
                "kernel": ["rbf"],
            },
            "notes": "Support Vector Classifier, SLOW on large datasets, needs scaling",
        },
    }
    # TODO: Consider adding CatBoost when dealing with categorical molecular features
    # TODO: Add HistGradientBoosting variants for very large datasets (>50k samples)
    # TODO: Consider stacking/voting ensembles for production-grade models


def train_qsar_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",  # 'xgboost', 'random_forest', 'lasso', 'svr', 'lgbm'
    run_rfe: bool = False,
    transform_target: bool = True,
    transform_method: Optional[str] = None,  # 'quantile_uniform', 'quantile_normal', 'yeojohnson', 'log1p', 'sqrt', None
    tune: bool = True,
    random_state: int = 42,
    verbose: bool = True,
    reg_params: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Advanced QSAR model training with automatic preprocessing and target transformation.

    Implements smart scaler selection (kurtosis-based), automatic target transformation,
    optional RFE feature selection, hyperparameter tuning via GridSearchCV, and optional
    regularization parameter control.

    Parameters:
    - X: Feature matrix (pandas DataFrame)
    - y: Target variable (pandas Series)
    - model_type: Model algorithm - 'xgboost', 'random_forest', 'lasso', 'svr', 'lgbm'
    - run_rfe: If True, apply Recursive Feature Elimination before training
    - transform_target: If True, apply target transformation
    - transform_method: Target transformation method ('quantile_uniform', 'quantile_normal',
                        'yeojohnson', 'log1p', 'sqrt', None)
    - tune: If True, perform GridSearchCV hyperparameter tuning
    - random_state: Random seed for reproducibility
    - verbose: If True, print progress information
    - reg_params: Optional dictionary of regularization parameters or other estimator kwargs.
        * If a value is a scalar, it is applied to the estimator with `set_params`.
        * If a value is a list, it is merged into the `param_grid` for GridSearchCV.

    Returns:
    - Trained model (GridSearchCV object if tune=True, else fitted pipeline)
    """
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
    from sklearn.model_selection import GridSearchCV
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    import warnings
    warnings.filterwarnings("ignore")

    import logging
    logging.getLogger("xgboost").setLevel(logging.ERROR)
    logging.getLogger("lightgbm").setLevel(logging.ERROR)

    # 1. Radical NaN cleanup - only keep complete cases in y
    mask = y.notnull()
    X_clean = X[mask].copy()
    y_clean = y[mask].copy()

    if len(y_clean) == 0:
        raise ValueError("All y values are NaN - cannot train model")

    if verbose:
        print(f"[train_qsar_model] Training samples after NaN cleanup: {len(y_clean)}")

    # 2. Kurtosis-based scaler selection
    avg_kurt = X_clean.apply(lambda col: col.kurt()).mean()
    scaler = RobustScaler() if avg_kurt > 3 else StandardScaler()
    scaler_name = "RobustScaler" if avg_kurt > 3 else "StandardScaler"
    if verbose:
        print(f"[train_qsar_model] Avg kurtosis: {avg_kurt:.2f} -> using {scaler_name}")

    # 3. Define base estimator and param grid
    model_type = model_type.lower()

    if model_type == "xgboost":
        base_estimator = XGBRegressor(
            random_state=random_state, n_jobs=-1, tree_method="hist"
        )
        param_grid = {
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1],
            "n_estimators": [100, 300],
            "subsample": [0.8, 1.0],
        }
    elif model_type == "random_forest":
        base_estimator = RandomForestRegressor(random_state=random_state, n_jobs=-1)
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [10, 20, None],
            "min_samples_leaf": [1, 2, 4],
        }
    elif model_type == "lasso":
        base_estimator = Lasso(random_state=random_state, max_iter=5000)
        param_grid = {"alpha": [0.01, 0.1, 1.0, 10.0]}
    elif model_type == "svr":
        base_estimator = SVR(cache_size=1000)
        param_grid = {"C": [0.1, 1.0, 10.0], "epsilon": [0.01, 0.1], "kernel": ["rbf"]}
    elif model_type == "lgbm":
        base_estimator = LGBMRegressor(random_state=random_state, n_jobs=-1)
        param_grid = {
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1],
            "n_estimators": [100, 300],
            "subsample": [0.8, 1.0],
        }
    else:
        raise ValueError(
            f"Unknown model_type: {model_type}. Use 'xgboost', 'random_forest', 'lasso', 'svr' or 'lgbm'"
        )

    if verbose:
        print(f"[train_qsar_model] Model type: {model_type}")

    # Apply reg_params: scalar values set on estimator; list values merged into param_grid
    if reg_params:
        for param_name, param_value in reg_params.items():
            if isinstance(param_value, list):
                # merge or replace param grid entry
                param_grid[param_name] = param_value
            else:
                # try to set as fixed estimator parameter
                try:
                    base_estimator.set_params(**{param_name: param_value})
                except Exception:
                    # If set_params fails, ignore and keep behavior explicit
                    if verbose:
                        print(f"[train_qsar_model] Warning: could not set parameter '{param_name}' on estimator")

    # 4. Build feature pipeline
    pipeline_steps = [("variance_filter", VarianceThreshold(threshold=0.01))]

    needs_scaling = model_type in ["lasso", "svr"]
    if needs_scaling:
        pipeline_steps.append(("scaler", scaler))
        if verbose:
            print(f"[train_qsar_model] Scaling enabled for {model_type}")

    if run_rfe:
        if model_type in ["xgboost", "random_forest"]:
            rfe_estimator = RandomForestRegressor(
                n_estimators=50, max_depth=5, random_state=random_state, n_jobs=-1
            )
        else:
            rfe_estimator = base_estimator

        n_features_to_select = max(int(X_clean.shape[1] * 0.5), 10)
        rfe = RFE(estimator=rfe_estimator, n_features_to_select=n_features_to_select, step=0.1)
        pipeline_steps.append(("rfe", rfe))
        if verbose:
            print(
                f"[train_qsar_model] RFE enabled - selecting {n_features_to_select} features from {X_clean.shape[1]}"
            )

    pipeline_steps.append(("regressor", base_estimator))
    feature_pipeline = Pipeline(pipeline_steps)

    # 5. Target transformation
    target_transformer = None
    transformer_name = "None"
    if transform_target:
        if transform_method == "quantile_uniform":
            target_transformer = QuantileTransformer(
                output_distribution="uniform",
                n_quantiles=min(len(y_clean), 500),
                random_state=random_state,
            )
            transformer_name = "QuantileTransformer (uniform)"
        elif transform_method == "quantile_normal":
            target_transformer = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=min(len(y_clean), 500),
                random_state=random_state,
            )
            transformer_name = "QuantileTransformer (normal)"
        elif transform_method == "yeojohnson":
            target_transformer = PowerTransformer(method="yeo-johnson")
            transformer_name = "Yeo-Johnson"
        elif transform_method == "log1p":
            target_transformer = FunctionTransformer(func=np.log1p, inverse_func=np.expm1)
            transformer_name = "Log1p"
        elif transform_method == "sqrt":
            target_transformer = FunctionTransformer(func=np.sqrt, inverse_func=lambda x: np.power(x, 2))
            transformer_name = "Square Root"
        elif transform_method is None:
            target_transformer = None
            transformer_name = "None"
        else:
            raise ValueError(
                f"Unknown transform_method: {transform_method}. Use 'quantile_uniform', 'quantile_normal', 'yeojohnson', 'log1p', or None"
            )

    if verbose:
        print(f"[train_qsar_model] Target transformer: {transformer_name}")

    if target_transformer is not None:
        model = TransformedTargetRegressor(regressor=feature_pipeline, transformer=target_transformer)
    else:
        model = feature_pipeline

    # 6. GridSearchCV for hyperparameter tuning
    if tune and param_grid:
        if verbose:
            print(f"[train_qsar_model] GridSearchCV tuning enabled with {len(param_grid)} hyperparameters")

        if target_transformer is not None:
            prefixed_grid = {f"regressor__regressor__{k}": v for k, v in param_grid.items()}
        else:
            prefixed_grid = {f"regressor__{k}": v for k, v in param_grid.items()}

        cv_model = GridSearchCV(
            model,
            param_grid=prefixed_grid,
            cv=5,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
            verbose=0,
        )
    else:
        cv_model = model

    # 7. Fit and time
    if verbose:
        print(f"[train_qsar_model] Starting training...")
    start_time = time.perf_counter()
    cv_model.fit(X_clean, y_clean)
    elapsed = time.perf_counter() - start_time

    if verbose:
        print(f"[train_qsar_model] [OK] Training completed in {elapsed:.2f}s")

    if tune and param_grid and hasattr(cv_model, "best_params_") and verbose:
        print(f"[train_qsar_model] Best params: {cv_model.best_params_}")
        print(f"[train_qsar_model] Best CV score (neg_MSE): {cv_model.best_score_:.4f}")

    return cv_model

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


def train_regression_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
    tune: bool = True,
    transformer: str | None = None,  # None, "auto", or explicit string
    fast: bool = False,
    verbose: bool = True,
    **kwargs,
) -> Any:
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
            ).ensemble.RandomForestRegressor(
                n_jobs=-1, random_state=42
            ),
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
                f"regressor__regressor__{k}": v
                for k, v in cfg["grid"].items()
            }
        else:
            param_grid = {f"regressor__{k}": v for k, v in cfg["grid"].items()}

        cv_model = GridSearchCV(
            model,
            param_grid=param_grid,
            cv=5,
            scoring="neg_mean_squared_error",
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
    scoring: str = "neg_mean_squared_error",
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
        scoring: Scoring metric
        n_jobs: Number of parallel jobs

    Returns:
        Tuple of (best model, best parameters)

    Example:
        model, params = grid_search_cv(X_train, y_train, model_type="svr")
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
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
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
    cv: int = 5,
    return_train_score: bool = True,
) -> Dict[str, pd.DataFrame]:
    
    # 1. Diccionario corregido para compatibilidad
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": "neg_mean_absolute_percentage_error",
        "explained_variance": "explained_variance",
    }

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=return_train_score,
        return_estimator=True,
    )

    results = {}
    metrics = list(scoring.keys())

    for metric in metrics:
        # 2. Lógica de signo mejorada
        # Invertimos si empieza con 'neg_' O si es RMSE/MAE/MAPE/MaxError para visualización
        should_invert = metric.startswith("neg_")
        
        test_scores = -cv_results[f"test_{metric}"] if should_invert else cv_results[f"test_{metric}"]
        train_scores = -cv_results[f"train_{metric}"] if should_invert else cv_results[f"train_{metric}"]

        df_metric = pd.DataFrame({
            "fold": range(1, cv + 1),
            "train_score": train_scores,
            "test_score": test_scores,
        })
        # Limpiamos el nombre de la métrica para el diccionario final
        clean_name = metric.replace("neg_", "")
        results[clean_name] = df_metric

    # RESUMEN COMPLETO
    print(f"{'=' * 60}")
    print(f"CV COMPLETO ({cv}-fold) - {type(model).__name__}")
    print(f"{'=' * 60}")

    summary = pd.DataFrame(
        {
            "Metric": ["R²", "RMSE", "MAE", "MAPE(%)", "Expl.Var"],
            "Test_Mean": [
                results["r2"]["test_score"].mean().round(4),
                results["rmse"]["test_score"].mean().round(4),
                results["mae"]["test_score"].mean().round(4),
                results["mape"]["test_score"].mean().round(4) * 100,
                results["explained_variance"]["test_score"].mean().round(4),
            ],
            "Test_Std": [
                results["r2"]["test_score"].std().round(4),
                results["rmse"]["test_score"].std().round(4),
                results["mae"]["test_score"].std().round(4),
                results["mape"]["test_score"].std().round(4) * 100,
                results["explained_variance"]["test_score"].std().round(4),
            ],
            "Train_Mean": [
                results["r2"]["train_score"].mean().round(4),
                results["rmse"]["train_score"].mean().round(4),
                results["mae"]["train_score"].mean().round(4),
                results["mape"]["train_score"].mean().round(4) * 100,
                results["explained_variance"]["train_score"].mean().round(4),
            ],
            "Overfitting(Gap)": [
                results["r2"]["train_score"].mean().round(4)
                - results["r2"]["test_score"].mean().round(4),
                "-",
                "-",
                "-",
                "-",
            ],
        }
    ).round(4)

    print(summary.to_string(index=False))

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
    scoring: str = "neg_mean_squared_error",
) -> Tuple[Any, Dict]:
    """
    Optimize model ALREADY IN MEMORY with grid search.

    Args:
        model: Model trained in memory
        X_train, y_train: Data for optimization
        model_type: Type for grid search (e.g.: 'xgboost')

    Returns:
        (optimized model, best parameters)

    Example:
        model_opt, params = optimize_in_memory(model, X_train, y_train, "xgboost")
    """
    print(f"Optimizando {type(model).__name__} en memoria...")

    # Usa grid search con tus funciones existentes
    param_grid = get_default_params(model_type)
    grid_model, best_params = grid_search_cv(
        X_train, y_train, model_type, param_grid, cv=cv, scoring=scoring
    )

    print(f"Optimización completa. Mejores params: {best_params}")
    return grid_model, best_params


def optimize_model(
    model_input: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    model_path: str = None,
    cv: int = 5,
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
    return optimize_in_memory(model, X_train, y_train, model_type, cv)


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
    if hasattr(model, 'get_params'):
        try:
            model_params = model.get_params()
        except (AttributeError, TypeError, ValueError):
            # Some models may not support get_params properly
            pass
    
    # Get best params if GridSearchCV
    if hasattr(model, 'best_params_'):
        model_params['best_params'] = model.best_params_
        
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
    **kwargs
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
        model_types = ['xgboost', 'random_forest', 'lasso', 'lgbm']
    
    trained_models = {}
    
    if verbose:
        print(f"[train_multiple_models] Training {len(model_types)} models sequentially...")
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
                **kwargs
            )
            
            trained_models[model_type] = model
            if verbose:
                print(f"[train_multiple_models] [OK] {model_type.upper()} training completed successfully")
            
        except Exception as e:
            if verbose:
                print(f"[train_multiple_models] [ERROR] Error training {model_type}: {str(e)}")
                print(f"[train_multiple_models] Skipping {model_type} and continuing with next model")
            continue
    
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"[train_multiple_models] Training complete!")
        print(f"[train_multiple_models] Successfully trained {len(trained_models)}/{len(model_types)} models")
        print(f"[train_multiple_models] Models: {', '.join(trained_models.keys())}")
    
    return trained_models


def create_ensemble(
    models: Dict[str, Any],
    model_names: Optional[List[str]] = None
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
            print(f"[create_ensemble] Warning: Model '{name}' not found in models dictionary. Skipping.")
            continue
        selected_models[name] = models[name]
    
    if not selected_models:
        raise ValueError("No valid models selected for ensemble. Check model names.")
    
    ensemble = {
        'models': selected_models,
        'model_names': list(selected_models.keys()),
        'n_models': len(selected_models)
    }
    
    print(f"[create_ensemble] Ensemble created with {ensemble['n_models']} models:")
    for name in ensemble['model_names']:
        print(f"  - {name}")
    
    return ensemble


def ensemble_predict_with_interval(
    ensemble: Dict[str, Any],
    X: pd.DataFrame,
    confidence: float = 0.95,
    aggregation: str = 'mean'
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
    if 'models' not in ensemble:
        raise ValueError("Invalid ensemble dictionary. Use create_ensemble() to create a valid ensemble.")
    
    models = ensemble['models']
    model_names = ensemble['model_names']
    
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
    if aggregation == 'mean':
        final_predictions = np.mean(predictions_array, axis=0)
    elif aggregation == 'median':
        final_predictions = np.median(predictions_array, axis=0)
    else:
        raise ValueError(f"Unknown aggregation method: {aggregation}. Use 'mean' or 'median'.")
    
    # Calculate standard deviation across models
    std_predictions = np.std(predictions_array, axis=0)
    
    # Calculate prediction intervals using normal approximation
    z_score = norm.ppf((1 + confidence) / 2)
    margin = z_score * std_predictions
    
    lower_bound = final_predictions - margin
    upper_bound = final_predictions + margin
    
    print(f"[ensemble_predict] Aggregation: {aggregation}")
    print(f"[ensemble_predict] Confidence level: {confidence * 100}%")
    print(f"[ensemble_predict] Mean std across predictions: {np.mean(std_predictions):.4f}")
    
    return {
        'predictions': final_predictions,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'std': std_predictions,
        'individual_predictions': individual_predictions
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
            "precision": make_scorer(precision_score, average='weighted', zero_division=0),
            "recall": make_scorer(recall_score, average='weighted', zero_division=0),
            "f1": make_scorer(f1_score, average='weighted', zero_division=0),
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

        df_metric = pd.DataFrame({
            "fold": range(1, cv + 1),
            "train_score": train_scores,
            "test_score": test_scores,
        })
        results[metric] = df_metric

    # Summary
    print(f"{'=' * 60}")
    print(f"CV CLASSIFICATION ({cv}-fold) - {type(model).__name__}")
    print(f"N_Classes: {n_classes} ({'Binary' if n_classes == 2 else 'Multiclass'})")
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
                results["precision"]["train_score"].mean() - results["precision"]["test_score"].mean(),
                results["recall"]["train_score"].mean() - results["recall"]["test_score"].mean(),
                results["f1"]["train_score"].mean() - results["f1"]["test_score"].mean(),
                results["roc_auc"]["train_score"].mean() - results["roc_auc"]["test_score"].mean(),
            ],
        }
    ).round(4)

    print(summary.to_string(index=False))

    # Additional info for multiclass
    if n_classes > 2:
        print(f"\n📊 Note: Precision, Recall, and F1 use 'weighted' average for multiclass")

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
    if hasattr(model, 'get_params'):
        try:
            model_params = model.get_params()
        except (AttributeError, TypeError, ValueError):
            # Some models may not support get_params properly
            pass
    
    if hasattr(model, 'best_params_'):
        model_params['best_params'] = model.best_params_
    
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
