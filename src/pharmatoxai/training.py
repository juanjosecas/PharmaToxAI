"""
Model training utilities with GridSearch and cross-validation.

This module provides training functions for both regression and classification tasks.
Supports multiple models out-of-the-box with sensible defaults.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from datetime import datetime
import os
import pickle
import joblib
import numpy as np
import pandas as pd

import sklearn
from scipy.stats import norm, skew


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


def _prefix_grid(grid: Dict[str, list], *, has_ttr: bool) -> Dict[str, list]:
    # Pipeline step fijo: "estimator"
    # TTR envuelve: regressor__<pipeline params>
    pref = "regressor__" if has_ttr else ""
    return {f"{pref}estimator__{k}": v for k, v in grid.items()}


def _make_regressor(model_type: str, random_state: int, n_jobs: int):
    """Create a bare regressor. No scaling, no pipeline, no tuning."""
    mt = model_type.lower()

    if mt == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
            objective="reg:squarederror",
        )

    if mt == "lgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )

    if mt == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            random_state=random_state,
            n_jobs=n_jobs,
            bootstrap=True,
        )

    if mt == "svr":
        from sklearn.svm import SVR

        return SVR(cache_size=2000)

    if mt == "lasso":
        from sklearn.linear_model import Lasso

        return Lasso(random_state=random_state, max_iter=100_000)

    if mt == "elasticnet":
        from sklearn.linear_model import ElasticNet

        return ElasticNet(random_state=random_state, max_iter=100_000)

    raise ValueError(f"Unknown regressor: {model_type}")


def _make_classifier(model_type: str, random_state: int, n_jobs: int):
    """Create a bare classifier. No scaling, no pipeline, no tuning."""
    mt = model_type.lower()

    if mt == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
            eval_metric="logloss",
        )

    if mt == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )

    if mt == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
        )

    if mt == "logistic":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            random_state=random_state,
            max_iter=5000,
        )

    if mt == "svc":
        from sklearn.svm import SVC

        return SVC(
            probability=True,
            cache_size=2000,
            random_state=random_state,
        )

    raise ValueError(f"Unknown classifier: {model_type}")


def _needs_scaling_regression(model_type: str) -> bool:
    """Linear and kernel models need scaling, trees don't."""
    return model_type.lower() in {"svr", "lasso", "elasticnet"}


def _needs_scaling_classification(model_type: str) -> bool:
    """Same idea as regression."""
    return model_type.lower() in {"logistic", "svc"}


def _select_scaler(X: pd.DataFrame):
    """Pick a scaler based on how ugly the distributions look."""
    avg_kurt = X.kurt(numeric_only=True).mean()
    # heavy tails -> robust, otherwise standard
    return RobustScaler() if avg_kurt > 3 else StandardScaler()


def _make_target_transformer(method: str | None, y: pd.Series):
    """Build a target transformer. Kept explicit on purpose."""
    from sklearn.preprocessing import (
        PowerTransformer,
        QuantileTransformer,
        FunctionTransformer,
    )
    import numpy as np

    if method is None:
        return None

    if method == "yeojohnson":
        return PowerTransformer(method="yeo-johnson")

    if method == "quantile_normal":
        return QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(len(y), 500),
        )

    if method == "log1p":
        return FunctionTransformer(np.log1p, np.expm1)

    if method == "sqrt":
        return FunctionTransformer(np.sqrt, lambda x: x**2)

    raise ValueError(f"Unknown target transform: {method}")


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


def train_qsar_regression(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",
    *,
    tune: bool = True,
    search: str = "grid",  # "grid" | "random" | "none"
    cv: int = 5,
    target_transform: str | None = None,
    run_rfe: bool = False,
    scoring: str = "neg_mean_absolute_error",
    n_jobs: int = -1,
    random_state: int = 42,
):
    """
    Train a QSAR regression model with optional tuning and target transform.

    This is the single entry point for regression models.
    """

    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.feature_selection import VarianceThreshold, RFE
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold

    # --- clean target ---
    y = pd.Series(y)
    mask = y.notna()
    Xc, yc = X.loc[mask], y.loc[mask]

    if len(yc) == 0:
        raise ValueError("All target values are NaN.")

    # --- base estimator ---
    estimator = _make_regressor(model_type, random_state, n_jobs)

    # --- feature pipeline ---
    steps = [("variance", VarianceThreshold(0.01))]

    if _needs_scaling_regression(model_type):
        steps.append(("scaler", _select_scaler(Xc)))

    if run_rfe:
        # if it can't rank features, better fail fast
        if not (
            hasattr(estimator, "coef_") or hasattr(estimator, "feature_importances_")
        ):
            raise ValueError(f"RFE not supported for {model_type}")
        steps.append(("rfe", RFE(estimator=estimator, step=0.1)))

    steps.append(("estimator", estimator))
    pipe = Pipeline(steps)

    # --- target transform ---
    transformer = _make_target_transformer(target_transform, yc)
    model = (
        TransformedTargetRegressor(
            regressor=pipe,
            transformer=transformer,
        )
        if transformer is not None
        else pipe
    )

    # --- tuning ---
    grid = _get_regression_param_grid(model_type)

    if tune and grid and search != "none":
        pref = "regressor__" if transformer else ""
        param_grid = {f"{pref}estimator__{k}": v for k, v in grid.items()}

        cv_obj = KFold(n_splits=cv, shuffle=True, random_state=random_state)

        if search == "random":
            model = RandomizedSearchCV(
                model,
                param_distributions=param_grid,
                n_iter=30,
                scoring=scoring,
                cv=cv_obj,
                n_jobs=n_jobs,
                random_state=random_state,
            )
        else:
            model = GridSearchCV(
                model,
                param_grid=param_grid,
                scoring=scoring,
                cv=cv_obj,
                n_jobs=n_jobs,
            )

    # --- fit ---
    model.fit(Xc, yc)
    return model


def _get_no_cv_splitter(n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a single split that trains and scores on the full dataset."""
    indices = np.arange(n_samples)
    return [(indices, indices)]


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


# =======================
# ==== Multi-model training and ensemble ====
# =======================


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

    from typing import Any
    from sklearn.preprocessing import LabelEncoder
    from sklearn.base import BaseEstimator
    from sklearn.model_selection import GridSearchCV
    from sklearn.utils.validation import check_is_fitted
    from sklearn.utils.multiclass import unique_labels
    from sklearn.exceptions import NotFittedError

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


def train_qsar_classification(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",
    *,
    tune: bool = True,
    cv: int = 5,
    run_rfe: bool = False,
    scoring: str | None = None,
    n_jobs: int = -1,
    random_state: int = 42,
):
    """
    Train a QSAR classification model.
    Always returns a ClassifierWithLabelEncoder.
    """

    from sklearn.pipeline import Pipeline
    from sklearn.feature_selection import VarianceThreshold, RFE
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.preprocessing import LabelEncoder

    # --- clean target ---
    y = pd.Series(y)
    mask = y.notna()
    Xc, yc = X.loc[mask], y.loc[mask]

    if yc.nunique() < 2:
        raise ValueError("Need at least two classes.")

    # --- encode labels if needed ---
    le = None
    y_fit = yc.values

    if yc.dtype.kind in {"O", "U"} or str(yc.dtype).startswith("category"):
        le = LabelEncoder()
        y_fit = le.fit_transform(yc.values)

    n_classes = len(np.unique(y_fit))
    if scoring is None:
        scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"

    # --- base estimator ---
    estimator = _make_classifier(model_type, random_state, n_jobs)

    # --- feature pipeline ---
    steps = [("variance", VarianceThreshold(0.01))]

    if _needs_scaling_classification(model_type):
        steps.append(("scaler", _select_scaler(Xc)))

    if run_rfe:
        steps.append(("rfe", RFE(estimator=estimator, step=0.1)))

    steps.append(("classifier", estimator))
    pipe = Pipeline(steps)

    # --- tuning ---
    grid = _get_classification_param_grid(model_type)

    if tune and grid:
        param_grid = {f"classifier__{k}": v for k, v in grid.items()}
        cv_obj = KFold(n_splits=cv, shuffle=True, random_state=random_state)

        pipe = GridSearchCV(
            pipe,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv_obj,
            n_jobs=n_jobs,
        )

    # --- fit ---
    pipe.fit(Xc, y_fit)

    return ClassifierWithLabelEncoder(pipe, le)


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
