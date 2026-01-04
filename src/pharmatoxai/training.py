"""
Model training utilities with GridSearch and cross-validation.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import time
import pickle
import joblib
import os
from datetime import datetime

from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    max_error,
    explained_variance_score,
)
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
import time
import pandas as pd
import numpy as np
from typing import Any, Dict, Optional


def _load_xgboost():
    """
    Import and return the XGBRegressor class.

    Example:
        XGBRegressor = _load_xgboost()
    """
    from xgboost import XGBRegressor

    return XGBRegressor


def _load_lightgbm():
    """
    Import and return the LGBMRegressor class.

    Example:
        LGBMRegressor = _load_lightgbm()
    """
    from lightgbm import LGBMRegressor

    return LGBMRegressor


def _load_catboost():
    """
    Import and return the CatBoostRegressor class.

    Example:
        CatBoostRegressor = _load_catboost()
    """
    from catboost import CatBoostRegressor

    return CatBoostRegressor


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


# we can use a model_list instead a model_type string, but is this more user-friendly?


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
    tune: bool = True,
    **kwargs,
) -> Any:
    """
    Entrena un modelo de regresión optimizado para QSAR/Toxicología.
    Implementa normalización de target, limpieza de varianza y búsqueda de hiperparámetros.
    """
    # 1. Lazy Imports Internos
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, QuantileTransformer
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.model_selection import GridSearchCV
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.svm import SVR
    from sklearn.linear_model import Ridge, Lasso, LinearRegression

    model_type = model_type.lower()

    # 2. Configuración de Modelos y Grillas de Búsqueda (Generalización)
    configs = {
        "xgboost": {
            "cls": lambda: __import__("xgboost").XGBRegressor(
                n_jobs=-1, random_state=42, tree_method="hist"
            ),
            "needs_scaling": False,
            "grid": {
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 300],
            },
        },
        "lgbm": {
            "cls": lambda: __import__("lightgbm").LGBMRegressor(
                n_jobs=-1, random_state=42, verbose=-1
            ),
            "needs_scaling": False,
            "grid": {"num_leaves": [31, 62], "learning_rate": [0.01, 0.1]},
        },
        "catboost": {
            "cls": lambda: __import__("catboost").CatBoostRegressor(
                random_seed=42, verbose=0, allow_writing_files=False
            ),
            "needs_scaling": False,
            "grid": {"depth": [4, 6], "iterations": [100, 200]},
        },
        "random_forest": {
            "cls": lambda: RandomForestRegressor(n_jobs=-1, random_state=42),
            "needs_scaling": False,
            "grid": {"max_depth": [10, 20, None], "min_samples_leaf": [1, 2, 4]},
        },
        "svr": {
            "cls": lambda: SVR(cache_size=1000),
            "needs_scaling": True,
            "grid": {"C": [0.1, 1, 10], "epsilon": [0.01, 0.1], "kernel": ["rbf"]},
        },
        "ridge": {
            "cls": lambda: Ridge(random_state=42),
            "needs_scaling": True,
            "grid": {"alpha": [0.1, 1.0, 10.0, 100.0]},
        },
        "lasso": {
            "cls": lambda: Lasso(random_state=42),
            "needs_scaling": True,
            "grid": {"alpha": [0.01, 0.1, 1.0]},
        },
        "linear_regression": {
            "cls": lambda: LinearRegression(n_jobs=-1),
            "needs_scaling": True,
            "grid": {},
        },
    }

    if model_type not in configs:
        raise ValueError(f"Modelo desconocido: {model_type}")

    selected = configs[model_type]

    # 3. Construcción del Pipeline de Features (Limpieza + Escalado)
    steps = [
        ("variance_selector", VarianceThreshold(threshold=0.01))
    ]  # Elimina cuasi-constantes

    if selected["needs_scaling"]:
        steps.append(("scaler", StandardScaler()))

    # Instanciación del estimador base
    base_estimator = selected["cls"]()
    # Merge de kwargs manuales sobre el estimador
    base_estimator.set_params(**kwargs)

    steps.append(("regressor", base_estimator))
    feature_pipeline = Pipeline(steps)

    # 4. TransformedTargetRegressor para manejar sesgos en toxicidad
    # QuantileTransformer mapea a normal para estabilizar la varianza del error
    model = TransformedTargetRegressor(
        regressor=feature_pipeline,
        transformer=QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(len(X_train), 500),
            random_state=42,
        ),
    )

    # 5. GridSearchCV para optimización de hiperparámetros
    if tune and selected["grid"]:
        # Mapeo de nombres para llegar al estimador dentro del pipeline y del meta-regresor
        param_grid = {
            f"regressor__regressor__{k}": v for k, v in selected["grid"].items()
        }

        cv_model = GridSearchCV(
            model,
            param_grid=param_grid,
            cv=5,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
    else:
        cv_model = model

    # 6. Entrenamiento y Timing
    start_time = time.perf_counter()
    cv_model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start_time

    print(f"--- {model_type.upper()} finalizado en {elapsed:.2f}s ---")

    return cv_model


def _print_interpretability(model: Any, feature_names: pd.Index):
    """
    Print basic interpretability information if available.

    Example:
        _print_interpretability(model, X_train.columns)
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]
        print("Top 10 Feature Importances:")
        for idx in indices:
            print(f"  {feature_names[idx]}: {importances[idx]:.4f}")

    elif hasattr(model, "coef_"):
        coefs = np.ravel(model.coef_)
        indices = np.argsort(np.abs(coefs))[::-1][:10]
        print("Top 10 Coefficients (Absolute):")
        for idx in indices:
            print(f"  {feature_names[idx]}: {coefs[idx]:.4f}")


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
    # Get base model
    if model_type.lower() == "xgboost":
        base_model = _load_xgboost()(random_state=42)
    elif model_type.lower() == "svr":
        base_model = SVR()
    elif model_type.lower() == "lgbm":
        base_model = _load_lightgbm()(random_state=42, verbose=-1)
    elif model_type.lower() == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        base_model = RandomForestRegressor(random_state=42)
    elif model_type.lower() == "catboost":
        base_model = _load_catboost()(random_seed=42, verbose=0)
    elif model_type.lower() == "ridge":
        from sklearn.linear_model import Ridge

        base_model = Ridge()
    elif model_type.lower() == "lasso":
        from sklearn.linear_model import Lasso

        base_model = Lasso()
    elif model_type.lower() == "linear_regression":
        from sklearn.linear_model import LinearRegression

        base_model = LinearRegression()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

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
    """
    Cross-validation COMPLETA con todas las métricas QSAR.

    Métricas incluidas:
    - R², RMSE, MAE, MAPE, Max Error, Explained Variance
    - Train/Test scores, std, min/max

    Returns:
        Dict con DataFrame por métrica (test/train scores por fold)

    Example:
        results = cross_validate_model(model, X, y, cv=5)
        print(results['r2'])  # DataFrame con R² por fold

    Plotting example:
        import matplotlib.pyplot as plt
        results = cross_validate_model(model, X, y, cv=5)
        plt.figure(figsize=(10,6))
        plt.boxplot([results['r2']['test_score'], results['rmse']['test_score']], labels=['R²', 'RMSE'])
        plt.title('Cross-validation Results')
        plt.ylabel('Score')
        plt.show()


    """
    # Todas las métricas QSAR estándar
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": "neg_mean_absolute_percentage_error",
        "neg_max_error": "neg_max_error",
        "explained_variance": "explained_variance",
    }

    # Ejecutar cross_validate (más completo que cross_val_score)
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=return_train_score,
        return_estimator=True,  # Guarda modelos por fold
    )

    # Convertir a DataFrame legible
    results = {}
    metrics = list(scoring.keys())

    for metric in metrics:
        test_scores = (
            -cv_results[f"test_{metric}"]
            if "neg_" in metric
            else cv_results[f"test_{metric}"]
        )
        train_scores = (
            -cv_results[f"train_{metric}"]
            if "neg_" in metric
            else cv_results[f"train_{metric}"]
        )

        df_metric = pd.DataFrame(
            {
                "fold": range(1, cv + 1),
                "train_score": train_scores,
                "test_score": test_scores,
            }
        )
        results[metric.replace("neg_", "")] = df_metric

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
    ad_scaler: Any = None,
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
    if ad_scaler is not None:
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
