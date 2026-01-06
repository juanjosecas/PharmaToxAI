"""
Model training utilities with GridSearch and cross-validation.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
import time
import pickle
import joblib
import os
from datetime import datetime
from scipy.stats import norm

from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    max_error,
    explained_variance_score,
)
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from scipy.stats import skew, kurtosis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    QuantileTransformer,
    PowerTransformer,
    FunctionTransformer,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV


def train_qsar_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost", # 'xgboost', 'random_forest', 'lasso', 'svr', 'lgbm'
    run_rfe: bool = False,
    transform_target: bool = True,
    transform_method: Optional[str] = None, # 'quantile_uniform', 'quantile_normal', 'yeojohnson', 'log1p', 'sqrt', None
    tune: bool = True,
    random_state: int = 42,
) -> Any:
    """
    Advanced QSAR model training with automatic preprocessing and target transformation.

    Implements smart scaler selection (kurtosis-based), automatic target transformation,
    optional RFE feature selection, and hyperparameter tuning via GridSearchCV.

    Args:
        transform_method:
        transform_target:
        X: Feature matrix (pandas DataFrame)
        y: Target variable (pandas Series)
        model_type: Model algorithm - 'xgboost', 'random_forest', 'lasso', 'svr'
        run_rfe: If True, apply Recursive Feature Elimination before training
        tune: If True, perform GridSearchCV hyperparameter tuning
        random_state: Random seed for reproducibility

    Returns:
        Trained model (GridSearchCV object if tune=True, else fitted pipeline)

    Example:
        >>> model = train_qsar_model(X_train, y_train, model_type='xgboost', run_rfe=True)
        >>> y_pred = model.predict(X_test)
    """
    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.feature_selection import VarianceThreshold, RFE
    from sklearn.preprocessing import (
        RobustScaler,
        StandardScaler,
        PowerTransformer,
        QuantileTransformer,
    )
    from sklearn.model_selection import GridSearchCV
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    # silencing warnings for cleaner output
    import warnings
    warnings.filterwarnings("ignore")

    # silencing warnings from xgboost and lightgbm
    import logging
    logging.getLogger("xgboost").setLevel(logging.ERROR)
    logging.getLogger("lightgbm").setLevel(logging.ERROR)



    # 1. Radical NaN cleanup - only keep complete cases in y
    mask = y.notnull()
    X_clean = X[mask].copy()
    y_clean = y[mask].copy()

    if len(y_clean) == 0:
        raise ValueError("All y values are NaN - cannot train model")

    print(f"[train_qsar_model] Training samples after NaN cleanup: {len(y_clean)}")

    # 2. Kurtosis-based scaler selection
    # High kurtosis (>3) indicates heavy tails/outliers -> use RobustScaler
    # Normal-ish distributions -> StandardScaler is fine
    avg_kurt = X_clean.apply(lambda col: col.kurt()).mean()
    scaler = RobustScaler() if avg_kurt > 3 else StandardScaler()
    scaler_name = "RobustScaler" if avg_kurt > 3 else "StandardScaler"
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
        # Lasso as baseline MLR with intrinsic feature selection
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

    print(f"[train_qsar_model] Model type: {model_type}")

    # 4. Build feature pipeline
    # Always remove near-zero variance features (chemical descriptors that don't vary)
    pipeline_steps = [("variance_filter", VarianceThreshold(threshold=0.01))]

    # Tree models don't need scaling, linear/SVM do
    needs_scaling = model_type in ["lasso", "svr"]
    if needs_scaling:
        pipeline_steps.append(("scaler", scaler))
        print(f"[train_qsar_model] Scaling enabled for {model_type}")

    # Optional: RFE for feature selection (slow but removes irrelevant chemical fragments)
    # Note: RFE with tree models is expensive - consider using feature_importances_ post-hoc instead
    if run_rfe:
        # Use a fast estimator for RFE to avoid slowdowns
        if model_type in ["xgboost", "random_forest"]:
            rfe_estimator = RandomForestRegressor(
                n_estimators=50, max_depth=5, random_state=random_state, n_jobs=-1
            )
        else:
            rfe_estimator = base_estimator

        n_features_to_select = max(
            int(X_clean.shape[1] * 0.5), 10
        )  # Keep at least 50% or 10 features
        rfe = RFE(
            estimator=rfe_estimator, n_features_to_select=n_features_to_select, step=0.1
        )
        pipeline_steps.append(("rfe", rfe))
        print(
            f"[train_qsar_model] RFE enabled - selecting {n_features_to_select} features from {X_clean.shape[1]}"
        )

    pipeline_steps.append(("regressor", base_estimator))
    feature_pipeline = Pipeline(pipeline_steps)

    # 5. the target transformation is from the EDA notebook
    # quantile_uniform, sqrt, yeojohnson, log1p, none, quantile_normal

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
            target_transformer = FunctionTransformer(
                func=np.log1p, inverse_func=np.expm1
            )
            transformer_name = "Log1p"
        elif transform_method == "sqrt":
            target_transformer = FunctionTransformer(
                func=np.sqrt, inverse_func=lambda x: np.power(x, 2)
            )
            transformer_name = "Square Root"
        elif transform_method is None: # no se hace la transformación
            target_transformer = None
            transformer_name = "None"
        else:
            raise ValueError(
                f"Unknown transform_method: {transform_method}. Use 'quantile_uniform', 'quantile_normal', 'yeojohnson', 'log1p', or None"
            )

    print(f"[train_qsar_model] Target transformer: {transformer_name}")

    # Wrap pipeline with TransformedTargetRegressor
    if target_transformer is not None:
        model = TransformedTargetRegressor(
            regressor=feature_pipeline, transformer=target_transformer
        )
    else:
        model = feature_pipeline

    # 6. GridSearchCV for hyperparameter tuning
    if tune and param_grid:
        print(
            f"[train_qsar_model] GridSearchCV tuning enabled with {len(param_grid)} hyperparameters"
        )

        # Important: prefix parameters correctly for nested pipeline
        # Structure: TransformedTargetRegressor -> Pipeline -> regressor
        if target_transformer is not None:
            # Need 'regressor__regressor__param' to reach the final estimator
            prefixed_grid = {
                f"regressor__regressor__{k}": v for k, v in param_grid.items()
            }
        else:
            # Just 'regressor__param' if no target transformation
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
    print(f"[train_qsar_model] Starting training...")
    start_time = time.perf_counter()
    cv_model.fit(X_clean, y_clean)
    elapsed = time.perf_counter() - start_time

    print(f"[train_qsar_model] ✓ Training completed in {elapsed:.2f}s")

    if tune and param_grid and hasattr(cv_model, "best_params_"):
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
    Selecciona transformador basado en skewness y presencia de outliers.
    Implementa Log1p para datos de potencia y Yeo-Johnson para distribuciones sesgadas.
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
    # 2. Configuración de modelos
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
        "max_error": "max_error", # Cambio aquí: sin 'neg_'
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
            "Metric": ["R²", "RMSE", "MAE", "MAPE(%)", "MaxError", "Expl.Var"],
            "Test_Mean": [
                results["r2"]["test_score"].mean(),
                results["rmse"]["test_score"].mean(),
                results["mae"]["test_score"].mean(),
                results["mape"]["test_score"].mean() * 100,
                results["max_error"]["test_score"].mean(),
                results["explained_variance"]["test_score"].mean(),
            ],
            "Test_Std": [
                results["r2"]["test_score"].std(),
                results["rmse"]["test_score"].std(),
                results["mae"]["test_score"].std(),
                results["mape"]["test_score"].std() * 100,
                results["max_error"]["test_score"].std(),
                results["explained_variance"]["test_score"].std(),
            ],
            "Train_Mean": [
                results["r2"]["train_score"].mean(),
                results["rmse"]["train_score"].mean(),
                results["mae"]["train_score"].mean(),
                results["mape"]["train_score"].mean() * 100,
                results["max_error"]["train_score"].mean(),
                results["explained_variance"]["train_score"].mean(),
            ],
            "Overfitting(Gap)": [
                results["r2"]["train_score"].mean()
                - results["r2"]["test_score"].mean(),
                "-",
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
    Optimiza modelo YA EN MEMORIA con grid search.

    Args:
        model: Modelo entrenado en memoria
        X_train, y_train: Datos para optimización
        model_type: Tipo para grid search (ej: 'xgboost')

    Returns:
        (modelo optimizado, mejores parámetros)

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
    Optimiza modelo desde archivo O memoria.

    Example:
        model_opt, params = optimize_model(model, X_train, y_train, "xgboost")
    """
    if model_path:  # Cargar de archivo
        import pickle
        import joblib

        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
        except:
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
    Guarda TODO para reconstruir experimento QSAR completo.

    Incluye: modelo, datos, scaler, CV, AD, metadata.

    Args:
        model: Modelo entrenado
        X_train, X_test, y_train, y_test: Datasets completos
        scaler: Scaler usado (StandardScaler, etc.)
        cv_results: Resultados cross_validate_model_complete()
        ad_flags, thresholds: Applicability Domain
        feature_names: Lista nombres features
        output_dir: Carpeta destino

    Returns:
        Dict con paths de archivos guardados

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

    # 6. METADATA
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
    Carga experimento completo para reproducir.
    Args:
        experiment_path: Carpeta del experimento guardado
        print_info: Si True, imprime resumen del experimento cargado

    Returns:
        Dict con modelo, datos, scaler, CV, AD, etc.

    Example
        loaded = load_experiment('experiment_complete/permeability_model_v1')


    """
    import json

    # Leer metadata
    meta_path = os.path.join(experiment_path, "metadata.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    loaded = {}

    # Cargar modelo
    model_path = metadata["saved_files"]["model"]
    loaded["model"] = joblib.load(model_path)

    # Cargar datos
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
    
    print(f"[train_multiple_models] Training {len(model_types)} models sequentially...")
    print(f"[train_multiple_models] Models to train: {', '.join(model_types)}")
    print(f"{'=' * 70}")
    
    for i, model_type in enumerate(model_types, 1):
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
                **kwargs
            )
            
            trained_models[model_type] = model
            print(f"[train_multiple_models] ✓ {model_type.upper()} training completed successfully")
            
        except Exception as e:
            print(f"[train_multiple_models] ✗ Error training {model_type}: {str(e)}")
            print(f"[train_multiple_models] Skipping {model_type} and continuing with next model")
            continue
    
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
            print(f"[ensemble_predict]   ✓ {name}: {len(y_pred)} predictions")
        except Exception as e:
            print(f"[ensemble_predict]   ✗ Error with {name}: {str(e)}")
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
