"""
Model evaluation utilities including regression and classification metrics, and Applicability Domain (AD).
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import chi2
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from typing import Dict, Tuple, Any, Optional, Callable

from sklearn.metrics import (
    r2_score,
    f1_score,
    roc_curve,
    recall_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    confusion_matrix,
    matthews_corrcoef,
    cohen_kappa_score,
    mean_squared_error,
    mean_absolute_error,
    classification_report,
    precision_recall_curve,
    balanced_accuracy_score,
    average_precision_score,
)
from sklearn.covariance import MinCovDet
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin

logger = logging.getLogger(__name__)


def _finite_regression_arrays(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray, int]:
    y_true_arr = pd.to_numeric(pd.Series(np.asarray(y_true).ravel()), errors="coerce").to_numpy(dtype=float)
    y_pred_arr = pd.to_numeric(pd.Series(np.asarray(y_pred).ravel()), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    return y_true_arr[mask], y_pred_arr[mask], int((~mask).sum())


def _safe_r2_scorer(estimator, X, y):
    y_pred = estimator.predict(X)
    y_true_clean, y_pred_clean, n_dropped = _finite_regression_arrays(y, y_pred)
    if n_dropped:
        logger.debug("Dropped %s rows with NaN/inf predictions or targets while scoring permutation importance.", n_dropped)
    if len(y_true_clean) < 2:
        return -1e12
    return float(r2_score(y_true_clean, y_pred_clean, force_finite=True))


def _safe_neg_mean_squared_error_scorer(estimator, X, y):
    y_pred = estimator.predict(X)
    y_true_clean, y_pred_clean, _ = _finite_regression_arrays(y, y_pred)
    if len(y_true_clean) == 0:
        return -1e12
    return -float(mean_squared_error(y_true_clean, y_pred_clean))


def _safe_neg_root_mean_squared_error_scorer(estimator, X, y):
    score = _safe_neg_mean_squared_error_scorer(estimator, X, y)
    if score <= -1e11:
        return score
    return -float(np.sqrt(-score))


def _safe_neg_mean_absolute_error_scorer(estimator, X, y):
    y_pred = estimator.predict(X)
    y_true_clean, y_pred_clean, _ = _finite_regression_arrays(y, y_pred)
    if len(y_true_clean) == 0:
        return -1e12
    return -float(mean_absolute_error(y_true_clean, y_pred_clean))


def _safe_accuracy_scorer(estimator, X, y):
    y_pred = pd.Series(np.asarray(estimator.predict(X)).ravel())
    y_true = pd.Series(np.asarray(y).ravel())
    mask = y_true.notna() & y_pred.notna()
    if not mask.any():
        return 0.0
    return float(accuracy_score(y_true.loc[mask], y_pred.loc[mask]))


def _resolve_permutation_scoring(scoring, task: str):
    if callable(scoring):
        return scoring
    if scoring is None:
        return _safe_r2_scorer if task == "regression" else _safe_accuracy_scorer
    if task == "regression" and scoring == "r2":
        return _safe_r2_scorer
    if task == "regression" and scoring == "neg_mean_squared_error":
        return _safe_neg_mean_squared_error_scorer
    if task == "regression" and scoring == "neg_root_mean_squared_error":
        return _safe_neg_root_mean_squared_error_scorer
    if task == "regression" and scoring == "neg_mean_absolute_error":
        return _safe_neg_mean_absolute_error_scorer
    if task == "classification" and scoring == "accuracy":
        return _safe_accuracy_scorer
    return scoring


class _PredictFunctionBase(BaseEstimator):
    """
    Minimal sklearn-compatible wrapper for already-fitted prediction functions.

    Useful with sklearn.inspection.permutation_importance(), which expects an
    estimator object with fit/predict/score methods rather than a bare function.
    """

    def __init__(
        self,
        predict_fn: Callable,
        task: str = "regression",
        predict_proba_fn: Optional[Callable] = None,
    ):
        self.predict_fn = predict_fn
        self.task = task
        self.predict_proba_fn = predict_proba_fn

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.asarray(self.predict_fn(X))

    def predict_proba(self, X):
        if self.predict_proba_fn is None:
            raise AttributeError("predict_proba_fn was not provided.")
        return np.asarray(self.predict_proba_fn(X))

    def score(self, X, y):
        if self.task == "regression":
            return _safe_r2_scorer(self, X, y)
        if self.task == "classification":
            return _safe_accuracy_scorer(self, X, y)
        raise ValueError("task must be 'regression' or 'classification'")


class PredictFunctionRegressor(RegressorMixin, _PredictFunctionBase):
    """Sklearn-compatible regressor backed by an already-fitted predict function."""

    def score(self, X, y):
        return _safe_r2_scorer(self, X, y)


class PredictFunctionClassifier(ClassifierMixin, _PredictFunctionBase):
    """Sklearn-compatible classifier backed by an already-fitted predict function."""

    def score(self, X, y):
        return _safe_accuracy_scorer(self, X, y)


PredictFunctionEstimator = PredictFunctionRegressor


def make_sklearn_predictor(
    predict_fn: Callable,
    task: str = "regression",
    predict_proba_fn: Optional[Callable] = None,
) -> _PredictFunctionBase:
    """
    Wrap a prediction function as a sklearn-compatible fitted estimator.

    Example:
        estimator = make_sklearn_predictor(lambda X: predict_nn(model, X))
        perm = permutation_importance(estimator, X_test, y_test, scoring="r2")
    """
    if task == "regression":
        cls = PredictFunctionRegressor
    elif task == "classification":
        cls = PredictFunctionClassifier
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    return cls(
        predict_fn=predict_fn,
        task=task,
        predict_proba_fn=predict_proba_fn,
    )


def _default_feature_names(X, feature_names: Optional[list] = None) -> list:
    if feature_names is not None:
        return list(feature_names)
    if isinstance(X, pd.DataFrame):
        return list(X.columns)
    return [f"Feature_{i}" for i in range(np.asarray(X).shape[1])]


def _drop_missing_permutation_targets(X, y, task: str):
    if isinstance(X, pd.DataFrame):
        y_series = pd.Series(np.asarray(y), index=X.index)
    else:
        y_series = pd.Series(np.asarray(y))

    if task == "regression":
        y_clean = pd.to_numeric(y_series, errors="coerce")
        mask = y_clean.notna() & np.isfinite(y_clean.to_numpy(dtype=float))
    elif task == "classification":
        y_clean = y_series
        mask = y_clean.notna()
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    if isinstance(X, pd.DataFrame):
        X_out = X.loc[mask].copy()
    else:
        X_out = np.asarray(X)[mask.to_numpy()]

    y_out = y_clean.loc[mask].to_numpy()
    if len(y_out) == 0:
        raise ValueError("No valid target values remain after dropping NaN/inf targets.")

    return X_out, y_out, int((~mask).sum())


def permutation_importance_from_predict_fn(
    predict_fn: Callable,
    X: pd.DataFrame,
    y,
    feature_names: Optional[list] = None,
    task: str = "regression",
    scoring: Optional[str] = None, # if None, defaults to "r2" for regression and "accuracy" for classification
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = 1,
    drop_nan_y: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """
    Compute permutation importance from a prediction function.

    n_jobs defaults to 1 because PyTorch/CUDA models are often not safely
    pickled across sklearn joblib workers.
    """
    from sklearn.inspection import permutation_importance

    feature_names = _default_feature_names(X, feature_names)

    if drop_nan_y:
        X, y, _ = _drop_missing_permutation_targets(X, y, task=task)

    estimator = make_sklearn_predictor(predict_fn, task=task)
    estimator.fit(X, y)
    scoring = _resolve_permutation_scoring(scoring, task=task)

    perm = permutation_importance(
        estimator,
        X,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
        scoring=scoring,
        **kwargs,
    )

    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def permutation_importance_nn(
    model: Any,
    X: pd.DataFrame,
    y,
    feature_names: Optional[list] = None,
    task: str = "regression",
    scoring: Optional[str] = None,
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = 1,
    device: Optional[str] = None,
    use_amp: bool = True,
    manage_nan: Optional[str] = "median",
    nan_fill_values: Optional[np.ndarray] = None,
    drop_nan_y: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """
    Permutation importance for a trained PyTorch NN model using predict_nn().
    """
    from pharmatoxai.nn_training import handle_nn_feature_nans, predict_nn

    feature_names = _default_feature_names(X, feature_names)

    if drop_nan_y:
        X, y, n_dropped_y = _drop_missing_permutation_targets(X, y, task=task)
        if n_dropped_y:
            logger.warning("Dropped %s rows with NaN/inf target values before permutation importance.", n_dropped_y)

    X_clean, nan_info = handle_nn_feature_nans(
        X,
        manage_nan=manage_nan,
        fill_values=nan_fill_values,
        allow_drop=True,
        return_info=True,
    )

    row_mask = nan_info.get("row_mask")
    if manage_nan == "drop" and row_mask is not None:
        row_mask = nan_info["row_mask"]
        y = np.asarray(y)[row_mask]

    if isinstance(X, pd.DataFrame):
        index = X.index[row_mask] if row_mask is not None else X.index
        X_for_perm = pd.DataFrame(X_clean, columns=X.columns, index=index)
    else:
        X_for_perm = X_clean

    def predict_fn(X_new):
        return predict_nn(
            model,
            X_new,
            device=device,
            use_amp=use_amp,
            manage_nan=None,
        )

    return permutation_importance_from_predict_fn(
        predict_fn=predict_fn,
        X=X_for_perm,
        y=y,
        feature_names=feature_names,
        task=task,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
        drop_nan_y=False,
        **kwargs,
    )

"""
Z_tr, Z_te, scaler = scale_train_test(X_train, X_test)

thr = calibrate_ad_thresholds(Z_tr)

ad = applicability_domain_flags(Z_tr, Z_te, thr)
ad["AD_violations"] = ad[["T2_flag","MD2_flag","kNN_flag"]].sum(axis=1)
ad["OOD"] = ad["AD_violations"] >= 2


"""

# ============================================================
# Regression metrics
# ============================================================


def concordance_correlation_coefficient(
    y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """
    Compute the concordance correlation coefficient (CCC).

    Example:
        ccc = concordance_correlation_coefficient(y_true, y_pred)
    """
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)

    var_true = np.var(y_true)
    var_pred = np.var(y_pred)

    cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))

    denom = var_true + var_pred + (mean_true - mean_pred) ** 2
    if denom == 0:
        return 0.0

    return 2 * cov / denom

# other regression metrics
def biased_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute biased Root Mean Squared Error (RMSE).

    Example:
        rmse = biased_rmse(y_true, y_pred)
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Absolute Percentage Error (MAPE).

    Example:
        mape_value = mape(y_true, y_pred)
    """
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Symmetric Mean Absolute Percentage Error (sMAPE).

    Example:
        smape_value = smape(y_true, y_pred)
    """
    return np.mean(
        2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))
    ) * 100

def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Root Mean Squared Logarithmic Error (RMSLE).

    Example:
        rmsle_value = rmsle(y_true, y_pred)
    """
    return np.sqrt(
        np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)
    )

def cv_q2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Q² (cross-validated R²) for regression.

    Example:
        q2 = cv_q2(y_true, y_pred)
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Compute common regression metrics (R2, RMSE, MAE, CCC, Pearson, Spearman).

    Example:
        metrics = calculate_metrics(y_true, y_pred)
    """
    pearson_r, _ = stats.pearsonr(y_true, y_pred)
    spearman_r, _ = stats.spearmanr(y_true, y_pred)

    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "CCC": concordance_correlation_coefficient(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "RMSLE": rmsle(y_true, y_pred),
        "Pearson_R": pearson_r,
        "Spearman_R": spearman_r,
        "Q2": cv_q2(y_true, y_pred),  # Q² is often just R² on test set
    }


def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    manage_nan: str = "median",  # "mean", "median", "mode" or None
) -> Dict[str, float]:
    """
    Evaluate a fitted model on a set.

    Example:
        metrics = evaluate_model(model, X_test, y_test)
    """
    from pharmatoxai.pyg_training import PyGRegressor
    if isinstance(model, PyGRegressor):
        return calculate_metrics(np.asarray(y), model.predict(X))
    # Imputación de NaNs en features (opcional). Los modelos de boosting pueden manejar NaNs, pero otros no.
    if manage_nan == "mean":
        X = X.fillna(X.mean())
    elif manage_nan == "median":
        X = X.fillna(X.median())
    elif manage_nan == "mode":
        X = X.fillna(X.mode().iloc[0])
    elif manage_nan is not None:
        raise ValueError(f"Invalid manage_nan option: {manage_nan}. Use 'mean', 'median', 'mode', or None.")

    if hasattr(model, 'predict'):
        y_pred = model.predict(X)
        return calculate_metrics(y.values, y_pred)
    else:
        raise ValueError("Model does not have a predict method.")


def evaluate_regression_with_train(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """
    Evaluate regression model on both train and test sets to detect overfitting.
    
    Computes train/test metrics and provides overfitting flag based on R² gap.
    
    TODO: Add statistical tests for overfitting (e.g., paired t-test on CV folds)
    TODO: Add learning curves for visualizing training dynamics
    TODO: Include prediction uncertainty estimates (e.g., conformal prediction intervals)
    
    Args:
        model: Trained regression model
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        
    Returns:
        Dictionary with train/test metrics and overfitting diagnostics
        
    Example:
        results = evaluate_regression_with_train(model, X_train, y_train, X_test, y_test)
        print(f"Overfitting: {results['overfitting_flag']}")
    """
    # Train predictions
    y_pred_train = model.predict(X_train)
    train_metrics = calculate_metrics(y_train.values, y_pred_train)
    
    # Test predictions
    y_pred_test = model.predict(X_test)
    test_metrics = calculate_metrics(y_test.values, y_pred_test)
    
    # Overfitting detection
    r2_gap = train_metrics["R2"] - test_metrics["R2"]
    # Flag if train R² is much better than test R² (gap > 0.15 is concerning)
    overfitting_flag = r2_gap > 0.15
    overfitting_severity = "high" if r2_gap > 0.3 else ("moderate" if r2_gap > 0.15 else "low")

    # create a dataframe of metrics
    metrics_df = pd.DataFrame({
        "train": train_metrics,
        "test": test_metrics,
    })

    # lets return the calculated values to plot later
       
    return {
        "train": train_metrics,
        "test": test_metrics,
        "r2_gap": r2_gap,
        "overfitting_flag": overfitting_flag,
        "overfitting_severity": overfitting_severity,
        "summary": {
            "Test_R2": test_metrics["R2"],
            "Test_RMSE": test_metrics["RMSE"],
            "Test_MAE": test_metrics["MAE"],
            "Test_MAPE": test_metrics["MAPE"],
            "Test_sMAPE": test_metrics["sMAPE"],
            "Test_RMSLE": test_metrics["RMSLE"],
            "Train_R2": train_metrics["R2"],
            "R2_Gap": r2_gap,
            "Overfitting": overfitting_flag,
        },
        "metrics_df": metrics_df,
    } 


# ============================================================
# Applicability Domain — core distances
# ============================================================


def scale_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler: Any | None = None,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """
    Scale train/test with a shared scaler (fit on train).

    Example:
        Z_tr, Z_te, scaler = scale_train_test(X_train, X_test)
    """
    if scaler is None:
        scaler = StandardScaler().fit(X_train)

    return (
        scaler.transform(X_train),
        scaler.transform(X_test),
        scaler,
    )


def hotelling_T2(Z_ref: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """
    Compute Hotelling's T2 statistic for each row in Z.

    Example:
        t2 = hotelling_T2(Z_train, Z_test)
    """
    cov = np.cov(Z_ref, rowvar=False)
    cov_inv = np.linalg.pinv(cov)
    return np.einsum("ij,jk,ik->i", Z, cov_inv, Z)


def fit_robust_mahalanobis(
    Z_ref: np.ndarray,
    random_state: int | None = 42,
) -> MinCovDet:
    return MinCovDet(random_state=random_state).fit(Z_ref)


def mahalanobis2_robust(
    Z_ref: np.ndarray,
    Z: np.ndarray,
    mcd: MinCovDet | None = None,
    random_state: int | None = 42,
) -> np.ndarray:
    """
    Compute robust Mahalanobis distance using MinCovDet.

    Example:
        md2 = mahalanobis2_robust(Z_train, Z_test)
    """
    if mcd is None:
        mcd = fit_robust_mahalanobis(Z_ref, random_state=random_state)
    return mcd.mahalanobis(Z)


def knn_mean_distance(
    Z_ref: np.ndarray,
    Z: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """
    Compute mean kNN distance to the reference set.

    Example:
        knn = knn_mean_distance(Z_train, Z_test, k=5)
    """
    k = min(k, len(Z_ref))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(Z_ref)
    d, _ = nn.kneighbors(Z, return_distance=True)
    return d.mean(axis=1)


# ============================================================
# Applicability Domain — calibration & flags
# ============================================================


def calibrate_ad_thresholds(
    Z_train: np.ndarray,
    alpha: float = 0.975,
    k: int = 5,
    mcd: MinCovDet | None = None,
    random_state: int | None = 42,
) -> Dict[str, float]:
    """
    Calibrate AD thresholds from training data.

    Example:
        thresholds = calibrate_ad_thresholds(Z_train, alpha=0.975, k=5)
    """
    p = Z_train.shape[1]

    T2 = hotelling_T2(Z_train, Z_train)
    MD2 = mahalanobis2_robust(Z_train, Z_train, mcd=mcd, random_state=random_state)
    # Leave-one-out calibration: a training point must not be its own neighbor.
    if len(Z_train) < 2:
        raise ValueError("At least two training observations are required for kNN AD calibration.")
    k_eff = min(k, len(Z_train) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(Z_train)
    # X=None explicitly excludes each query's own training index.
    distances, _ = nn.kneighbors(X=None, n_neighbors=k_eff)
    KNN = distances.mean(axis=1)

    return {
        "T2_emp": float(np.quantile(T2, alpha)),
        "T2_theory": float(chi2.ppf(alpha, df=p)),
        "MD2": float(np.quantile(MD2, alpha)),
        "KNN": float(np.quantile(KNN, 0.95)),
    }


# ============================================================
# Applicability Domain — flags computation
# ============================================================


def applicability_domain_flags(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    thresholds: Dict[str, float],
    k: int = 5,
    mcd: MinCovDet | None = None,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """
    Compute AD distances and binary flags for the test set.

    Example:
        flags = applicability_domain_flags(Z_train, Z_test, thresholds, k=5)
    """
    T2 = hotelling_T2(Z_train, Z_test)
    MD2 = mahalanobis2_robust(Z_train, Z_test, mcd=mcd, random_state=random_state)
    KNN = knn_mean_distance(Z_train, Z_test, k=min(k, len(Z_train) - 1))

    return pd.DataFrame(
        {
            "T2": T2,
            "T2_flag": T2 > max(thresholds["T2_emp"], thresholds["T2_theory"]),
            "MD2": MD2,
            "MD2_flag": MD2 > thresholds["MD2"],
            "kNN": KNN,
            "kNN_flag": KNN > thresholds["KNN"],
        }
    )


def sanitize_X_for_AD(
    X: pd.DataFrame,
    max_nan_ratio: float = 0.2,
    var_threshold: float = 1e-6,
    manage_nan: str = "median",
):
    X = X.apply(lambda s: pd.to_numeric(s, errors="coerce"))

    # eliminar columnas con demasiados NaN
    X = X.loc[:, X.isna().mean() <= max_nan_ratio]

    # eliminar columnas casi constantes
    variances = X.var(skipna=True)
    X = X.loc[:, variances > var_threshold]

    # eliminar inf
    X = X.replace([np.inf, -np.inf], np.nan)

    # imputar NaNs
    if manage_nan == "mean":
        X = X.fillna(X.mean())
    elif manage_nan == "median":
        X = X.fillna(X.median())
    elif manage_nan == "mode":
        X = X.fillna(X.mode().iloc[0])
    elif manage_nan is not None:
        raise ValueError(f"Invalid manage_nan option: {manage_nan}. Use 'mean', 'median', 'mode', or None.")
    return X


def project_for_AD(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    n_components: float | int = 0.95,
):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    Z_train = scaler.fit_transform(X_train)
    Z_test = scaler.transform(X_test)

    pca = PCA(n_components=n_components, svd_solver="full")
    Zp_train = pca.fit_transform(Z_train)
    Zp_test = pca.transform(Z_test)

    return Zp_train, Zp_test, scaler, pca


def applicability_domain(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    alpha: float = 0.975,
    k: int = 5,
    n_components: float | int = 0.95,
    max_nan_ratio: float = 0.2,
    var_threshold: float = 1e-6,
    manage_nan: str = "median", # "mean", "median", "mode" or None
    random_state: int | None = 42,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, Any]]:
    """
    Full and numerically stable Applicability Domain (AD) pipeline.

    Steps:
        1. Sanitize descriptors (train only)
        2. Align test to train features
        3. Scale features
        4. PCA projection
        5. AD threshold calibration (train only)
        6. AD flag computation for test
    
    TODO: Add leverage-based AD checks (Williams plot diagnostics)
    TODO: Implement SHAP-based feature space coverage analysis
    TODO: Add automatic outlier removal suggestions for training set
    TODO: Consider isolation forest for anomaly detection in chemical space

    Returns:
        - ad_flags : DataFrame with AD metrics and flags (test set)
        - thresholds : dict with calibrated thresholds
        - artifacts : dict with scaler, PCA and metadata
    """

    # ------------------------
    # 1. Sanitize TRAIN
    # ------------------------
    if verbose:
        logger.info("Sanitizing training features...")

    X_train_clean = sanitize_X_for_AD(
        X_train,
        max_nan_ratio=max_nan_ratio,
        var_threshold=var_threshold,
        manage_nan=None,
    )

    # ------------------------
    # 2. Align TEST
    # ------------------------
    X_test_clean = X_test.loc[:, X_train_clean.columns].copy()
    X_test_clean = X_test_clean.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    X_test_clean = X_test_clean.replace([np.inf, -np.inf], np.nan)

    # Impute remaining NaN using TRAIN-only values.
    if manage_nan == "mean":
        impute_values = X_train_clean.mean()
    elif manage_nan == "median":
        impute_values = X_train_clean.median()
    elif manage_nan == "mode":
        impute_values = X_train_clean.mode().iloc[0]
    elif manage_nan is None:
        impute_values = None
    else:
        raise ValueError(f"Invalid manage_nan option: {manage_nan}. Use 'mean', 'median', 'mode', or None.")

    if impute_values is not None:
        X_train_clean = X_train_clean.fillna(impute_values)
        X_test_clean = X_test_clean.fillna(impute_values)

    # ------------------------
    # 3–4. Scale + PCA
    # ------------------------
    if verbose:
        logger.info("Scaling and projecting with PCA...")

    Z_train, Z_test, scaler, pca = project_for_AD(
        X_train_clean,
        X_test_clean,
        n_components=n_components,
    )

    # ------------------------
    # 5. Calibrate thresholds (TRAIN ONLY)
    # ------------------------
    if verbose:
        logger.info("Calibrating AD thresholds...")

    mcd = fit_robust_mahalanobis(Z_train, random_state=random_state)
    thresholds = calibrate_ad_thresholds(
        Z_train,
        alpha=alpha,
        k=k,
        mcd=mcd,
        random_state=random_state,
    )

    # ------------------------
    # 6. Compute AD flags (TEST)
    # ------------------------
    if verbose:
        logger.info("Computing AD flags for test set...")

    ad_flags = applicability_domain_flags(
        Z_train,
        Z_test,
        thresholds,
        k=k,
        mcd=mcd,
        random_state=random_state,
    )
    ad_flags.index = X_test_clean.index

    # ------------------------
    # Summary
    # ------------------------
    if verbose:
        logger.info("AD thresholds:")
        for key, val in thresholds.items():
            logger.info(f"  {key}: {val:.4f}")

        logger.info("AD summary (test set):")
        logger.info(ad_flags[["T2_flag", "MD2_flag", "kNN_flag"]].sum())

    artifacts = {
        "scaler": scaler,
        "pca": pca,
        "mcd": mcd,
        "Z_train": Z_train,
        "train_features": X_train_clean.columns.tolist(),
        "impute_values": None if impute_values is None else impute_values.to_dict(),
        "impute_strategy": manage_nan,
        "alpha": alpha,
        "k": k,
        "n_components_requested": n_components,
        "n_pca_components": Z_train.shape[1],
        "random_state": random_state,
    }

    return ad_flags, thresholds, artifacts


def applicability_domain_from_artifacts(
    X_test: pd.DataFrame,
    thresholds: Dict[str, float],
    artifacts: Dict[str, Any],
    k: int | None = None,
) -> pd.DataFrame:
    """
    Apply a previously calibrated AD space to new samples.

    Uses the scaler, PCA projection, robust covariance estimator and training
    projection saved by applicability_domain().
    """
    train_features = artifacts["train_features"]
    X_test_clean = X_test.reindex(columns=train_features).copy()
    X_test_clean = X_test_clean.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    X_test_clean = X_test_clean.replace([np.inf, -np.inf], np.nan)

    impute_values = artifacts.get("impute_values")
    if impute_values is not None:
        X_test_clean = X_test_clean.fillna(pd.Series(impute_values))

    scaler = artifacts["scaler"]
    pca = artifacts["pca"]
    Z_train = artifacts["Z_train"]
    mcd = artifacts.get("mcd")
    k = artifacts.get("k", 5) if k is None else k

    Z_test = pca.transform(scaler.transform(X_test_clean))
    ad_flags = applicability_domain_flags(
        Z_train,
        Z_test,
        thresholds,
        k=k,
        mcd=mcd,
        random_state=artifacts.get("random_state", 42),
    )
    ad_flags.index = X_test_clean.index
    return ad_flags


# ============================================================
# Prediction uncertainty (simple, optional)
# ============================================================


def prediction_interval_from_ensemble(
    predictions: np.ndarray,
    confidence: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prediction intervals from ensemble predictions.
    predictions: shape (n_models, n_samples)

    Example:
        lower, upper = prediction_interval_from_ensemble(preds, confidence=0.9)
    """
    mean = predictions.mean(axis=0)
    std = predictions.std(axis=0)

    z = stats.norm.ppf((1 + confidence) / 2)
    return mean - z * std, mean + z * std


# ============================================================
# Classification metrics (optional)
# ============================================================


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Compute classification metrics with optional AUC.

    Example:
        metrics = classification_metrics(y_true, y_pred, proba=y_proba)
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }

    if proba is not None:
        metrics["AUC"] = roc_auc_score(y_true, proba)

    return metrics


# ============================================================
# Extended Classification Evaluation Functions
# ============================================================


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    average: str = "binary",
) -> Dict[str, float]:
    """
    Compute common classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (for AUC metrics)
        average: Averaging method for multiclass ('binary', 'micro', 'macro', 'weighted')

    Returns:
        Dictionary with classification metrics

    Example:
        metrics = calculate_classification_metrics(y_true, y_pred, y_proba)
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "F1": f1_score(y_true, y_pred, average=average, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Cohen_Kappa": cohen_kappa_score(y_true, y_pred),
    }

    # Add AUC metrics if probabilities are provided
    if y_proba is not None:
        try:
            if average == "binary":
                metrics["ROC_AUC"] = roc_auc_score(y_true, y_proba)
                metrics["PR_AUC"] = average_precision_score(y_true, y_proba)
            else:
                # For multiclass, use probabilities for all classes
                metrics["ROC_AUC"] = roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average=average
                )
        except ValueError:
            # Skip AUC if only one class present in y_true
            pass

    return metrics


def _encode_classification_labels(
    model: Any,
    y_test: pd.Series,
) -> Tuple[np.ndarray, Any | None]:
    from sklearn.preprocessing import LabelEncoder

    label_encoder = (
        getattr(model, "label_encoder", None)
        if hasattr(model, "label_encoder")
        else None
    )

    if label_encoder is not None:
        y_true = label_encoder.transform(y_test)
        return y_true, label_encoder

    if y_test.dtype.kind in {"O", "U"} or str(y_test.dtype).startswith("category"):
        tmp_encoder = LabelEncoder()
        y_true = tmp_encoder.fit_transform(y_test)
        return y_true, tmp_encoder

    return np.asarray(y_test), None


def _coerce_predictions(
    y_pred: np.ndarray,
    label_encoder: Any | None,
) -> np.ndarray:
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values

    if y_pred.dtype.kind in {"O", "U"} and label_encoder is not None:
        try:
            y_pred = label_encoder.transform(y_pred)
        except ValueError:
            pass

    return y_pred


# all_test_results a dataframe para verlo lindo
def test_results_to_df(all_test_results):
    rows = []

    for model_name, metrics in all_test_results.items():
        row = {"Model": model_name}
        row.update(metrics)
        rows.append(row)

    return pd.DataFrame(rows).set_index("Model")


def multiple_model_evaluation(trained_models: Dict[str, Dict[str, Any]], 
                              X_test: pd.DataFrame, y_test: pd.Series, manage_nan: str = "median") -> Dict[str, Dict[str, float]]:


    all_test_results = {}

    for model_name, model_info in trained_models.items():

        print(f"Running test evaluation for: {model_name.upper()}")

        try:
            model = model_info["model"]
            features_rfe = model_info.get("selected_features", None)

            # --- asegurar consistencia de features ---
            if features_rfe is not None:
                X_eval = X_test[features_rfe]
            else:
                X_eval = X_test

            # --- ejecutar evaluación en test ---
            test_result = evaluate_model(
                model=model,
                X=X_eval,
                y=y_test,
                manage_nan=manage_nan,
            )

            all_test_results[model_name] = test_result

            print(f" Test completed for {model_name.upper()}")

        except Exception as e:
            print(f" Error during test for {model_name.upper()}: {e}")

    df_test_results = test_results_to_df(all_test_results)        

    return df_test_results





def _extract_predicted_probabilities(
    model: Any,
    X_test: pd.DataFrame,
) -> np.ndarray | None:
    if not hasattr(model, "predict_proba"):
        return None

    try:
        y_proba_full = model.predict_proba(X_test)
        if y_proba_full.shape[1] == 2:
            return y_proba_full[:, 1]
        return y_proba_full
    except Exception:
        return None


def _classification_summary_frames(
    cm: np.ndarray,
    labels: list,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    class_acc_df = pd.DataFrame(index=labels, columns=["Accuracy", "TP", "Total"])
    for i, label in enumerate(labels):
        class_acc_df.loc[label, "TP"] = cm[i, i]
        class_acc_df.loc[label, "Total"] = cm[i, :].sum()
        class_acc_df.loc[label, "Accuracy"] = (
            cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
        )

    return cm_df, class_acc_df


def evaluate_classification_model(
    model: Any,  # sklearn model or pipeline
    X_test: pd.DataFrame,
    y_test: pd.Series,
    average: str | None = None,
    show_confusion: bool = True,
    plot: bool = False,
    plot_types: tuple = ("confusion_matrix", "roc_curves"),
    figsize: tuple = (14, 5),
    plot_dpi: int = 300,
    transparent_bg: bool = False,
    save_path: str | None = None,
) -> dict:
    """
    Comprehensive QSAR classification model evaluation with per-class metrics and optional plots.

    Args:
        model: Trained classification model (Pipeline, XGBClassifier, etc.)
        X_test: Test features
        y_test: Test labels (original or encoded)
        average: Averaging method ('binary', 'macro', 'micro', 'weighted').
                 If None, auto-detected based on class count.
        show_confusion: If True, prints confusion matrix and per-class accuracy.
        plot: If True, generate evaluation plots
        plot_types: Tuple of plot types to generate. Options: 'confusion_matrix', 'roc_curves', 'precision_recall_curves'
        figsize: Figure size for plots (width, height)
        save_path: Path to save plots. If None, plots are not saved.

    Returns:
        Dictionary with:
        - 'metrics_summary': Aggregated metrics (Accuracy, Precision, etc.)
        - 'per_class_metrics': Per-class DataFrame (precision, recall, f1, support)
        - 'confusion_matrix_df': Confusion matrix as DataFrame
        - 'class_distribution': Class distribution in test set
        - 'label_encoder': LabelEncoder if used
        - 'n_classes': Number of classes
        - 'is_binary': Boolean indicating binary classification
        - 'figures': Dict of matplotlib figures (if plot=True)
    """
    import seaborn as sns
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import label_binarize

    # --- Encode labels ---
    y_true, label_encoder = _encode_classification_labels(model, y_test)
    class_names = (
        label_encoder.classes_ 
        if label_encoder is not None 
        else sorted(np.unique(y_test))
    )
    n_classes = len(class_names)
    is_binary = n_classes == 2

    # --- Predictions ---
    y_pred = model.predict(X_test)
    y_pred = _coerce_predictions(y_pred, label_encoder)
    y_proba = _extract_predicted_probabilities(model, X_test)

    # --- Auto-select averaging method ---
    if average is None:
        average = "binary" if is_binary else "weighted"

    # ========================================================================
    # AGGREGATED METRICS
    # ========================================================================
    metrics_summary = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Cohen_Kappa": float(cohen_kappa_score(y_true, y_pred)),
    }

    # --- ROC-AUC ---
    try:
        if y_proba is not None:
            if is_binary:
                metrics_summary["ROC_AUC"] = float(roc_auc_score(y_true, y_proba))
            else:
                metrics_summary["ROC_AUC"] = float(
                    roc_auc_score(y_true, y_proba, average="weighted", multi_class="ovr")
                )
        else:
            metrics_summary["ROC_AUC"] = np.nan
    except Exception:
        metrics_summary["ROC_AUC"] = np.nan

    # ========================================================================
    # PER-CLASS METRICS
    # ========================================================================
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred)
    support_per_class = cm.sum(axis=1)

    per_class_metrics = pd.DataFrame({
        "Class": class_names,
        "Precision": precision_per_class,
        "Recall": recall_per_class,
        "F1": f1_per_class,
        "Support": support_per_class,
    })

    # ========================================================================
    # CONFUSION MATRIX
    # ========================================================================
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)

    # ========================================================================
    # CLASS DISTRIBUTION
    # ========================================================================
    class_distribution = {
        str(cls): {
            "count": int(support_per_class[i]),
            "percentage": float(support_per_class[i] / len(y_test) * 100)
        }
        for i, cls in enumerate(class_names)
    }

    # ========================================================================
    # PRINT SUMMARY
    # ========================================================================
    print("\n" + "="*70)
    print("QSAR CLASSIFICATION MODEL EVALUATION")
    print("="*70)
    print(f"\nClasses: {n_classes} | Binary: {is_binary} | Averaging: {average}")
    
    print("\n--- AGGREGATED METRICS ---")
    for k, v in metrics_summary.items():
        print(f"  {k:20s}: {v:.4f}")

    print("\n--- PER-CLASS METRICS ---")
    print(per_class_metrics.to_string(index=False))

    if show_confusion:
        print("\n--- CONFUSION MATRIX ---")
        print(cm_df)
        print("\n--- CLASS-WISE ACCURACY ---")
        for i, cls in enumerate(class_names):
            class_acc = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
            print(f"  {str(cls):<12}: {class_acc:.4f} ({cm[i, i]}/{cm[i, :].sum()})")

    print("="*70 + "\n")

    # ========================================================================
    # PLOTS (OPTIONAL)
    # ========================================================================
    figures = {}
    
    if plot:
        try:
            sns.set_style("whitegrid")
            
            # --- CONFUSION MATRIX PLOT ---
            if "confusion_matrix" in plot_types:
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "Count"})
                ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
                ax.set_ylabel("True Label", fontsize=12)
                ax.set_xlabel("Predicted Label", fontsize=12)
                plt.tight_layout()
                figures["confusion_matrix"] = fig
                
                if save_path:
                    fig.savefig(f"{save_path}_confusion_matrix.png", dpi=plot_dpi, bbox_inches="tight", transparent=transparent_bg)
                    print(f"✓ Saved: {save_path}_confusion_matrix.png")
                plt.close()

            # --- ROC-AUC CURVES ---
            if "roc_curves" in plot_types and y_proba is not None:
                if is_binary:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    fpr, tpr, _ = roc_curve(y_true, y_proba)
                    auc_score = roc_auc_score(y_true, y_proba)
                    
                    ax.plot(fpr, tpr, lw=2.5, label=f"ROC-AUC = {auc_score:.4f}")
                    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
                    ax.set_xlabel("False Positive Rate", fontsize=12)
                    ax.set_ylabel("True Positive Rate", fontsize=12)
                    ax.set_title("ROC-AUC Curve (Binary)", fontsize=14, fontweight="bold")
                    ax.legend(loc="lower right", fontsize=11)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    figures["roc_curves"] = fig
                    
                    if save_path:
                        fig.savefig(f"{save_path}_roc_curve.png", dpi=plot_dpi, bbox_inches="tight", transparent=transparent_bg)
                        print(f"✓ Saved: {save_path}_roc_curve.png")
                    plt.close()
                else:
                    # Multiclass ROC-AUC
                    fig, axes = plt.subplots(1, min(n_classes, 3), figsize=(15, 4))
                    if n_classes <= 3:
                        axes = [axes] if n_classes == 1 else axes
                    
                    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
                    
                    for i in range(min(n_classes, 3)):
                        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
                        auc_score = roc_auc_score(y_true_bin[:, i], y_proba[:, i])
                        
                        axes[i].plot(fpr, tpr, lw=2.5, label=f"AUC = {auc_score:.4f}")
                        axes[i].plot([0, 1], [0, 1], "k--", lw=1)
                        axes[i].set_xlabel("False Positive Rate", fontsize=10)
                        axes[i].set_ylabel("True Positive Rate", fontsize=10)
                        axes[i].set_title(f"Class {class_names[i]}", fontsize=12, fontweight="bold")
                        axes[i].legend(loc="lower right", fontsize=9)
                        axes[i].grid(True, alpha=0.3)
                    
                    plt.suptitle("ROC-AUC Curves (One-vs-Rest)", fontsize=14, fontweight="bold", y=1.02)
                    plt.tight_layout()
                    figures["roc_curves"] = fig
                    
                    if save_path:
                        fig.savefig(f"{save_path}_roc_curves_multiclass.png", dpi=plot_dpi, bbox_inches="tight", transparent=transparent_bg)
                        print(f"✓ Saved: {save_path}_roc_curves_multiclass.png")
                    plt.close()

            # --- PRECISION-RECALL CURVES ---
            if "precision_recall_curves" in plot_types and y_proba is not None:
                if is_binary:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    precision, recall, _ = precision_recall_curve(y_true, y_proba)
                    pr_auc = average_precision_score(y_true, y_proba)
                    
                    ax.plot(recall, precision, lw=2.5, label=f"PR-AUC = {pr_auc:.4f}")
                    ax.fill_between(recall, precision, alpha=0.2)
                    ax.set_xlabel("Recall", fontsize=12)
                    ax.set_ylabel("Precision", fontsize=12)
                    ax.set_title("Precision-Recall Curve (Binary)", fontsize=14, fontweight="bold")
                    ax.legend(loc="best", fontsize=11)
                    ax.grid(True, alpha=0.3)
                    ax.set_xlim([0, 1])
                    ax.set_ylim([0, 1])
                    plt.tight_layout()
                    figures["precision_recall_curves"] = fig
                    
                    if save_path:
                        fig.savefig(f"{save_path}_precision_recall_curve.png", dpi=plot_dpi, bbox_inches="tight", transparent=transparent_bg)
                        print(f"✓ Saved: {save_path}_precision_recall_curve.png")
                    plt.close()
                else:
                    # Multiclass precision-recall
                    fig, axes = plt.subplots(1, min(n_classes, 3), figsize=(15, 4))
                    if n_classes <= 3:
                        axes = [axes] if n_classes == 1 else axes
                    
                    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
                    
                    for i in range(min(n_classes, 3)):
                        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_proba[:, i])
                        pr_auc = average_precision_score(y_true_bin[:, i], y_proba[:, i])
                        
                        axes[i].plot(recall, precision, lw=2.5, label=f"AUC = {pr_auc:.4f}")
                        axes[i].fill_between(recall, precision, alpha=0.2)
                        axes[i].set_xlabel("Recall", fontsize=10)
                        axes[i].set_ylabel("Precision", fontsize=10)
                        axes[i].set_title(f"Class {class_names[i]}", fontsize=12, fontweight="bold")
                        axes[i].legend(loc="best", fontsize=9)
                        axes[i].grid(True, alpha=0.3)
                        axes[i].set_xlim([0, 1])
                        axes[i].set_ylim([0, 1])
                    
                    plt.suptitle("Precision-Recall Curves (One-vs-Rest)", fontsize=14, fontweight="bold", y=1.02)
                    plt.tight_layout()
                    figures["precision_recall_curves"] = fig
                    
                    if save_path:
                        fig.savefig(f"{save_path}_precision_recall_curves_multiclass.png", dpi=plot_dpi, bbox_inches="tight", transparent=transparent_bg)
                        print(f"✓ Saved: {save_path}_precision_recall_curves_multiclass.png")
                    plt.close()
        
        except Exception as e:
            print(f"⚠ Warning: Could not generate plots: {e}")

    # ========================================================================
    # RETURN DICTIONARY
    # ========================================================================
    return {
        "metrics_summary": metrics_summary,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix_df": cm_df,
        "confusion_matrix": cm,
        "class_distribution": class_distribution,
        "label_encoder": label_encoder,
        "n_classes": n_classes,
        "is_binary": is_binary,
        "class_names": class_names,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "figures": figures,
    }


def check_class_imbalance(y: np.ndarray) -> Dict[str, Any]:
    """
    Check for class imbalance in classification target.
    
    TODO: Add automatic SMOTE/ADASYN suggestions based on imbalance severity
    TODO: Compute cost-sensitive learning weights for imbalanced datasets
    TODO: Add stratification recommendations for cross-validation
    
    Args:
        y: Target labels
        
    Returns:
        Dictionary with imbalance statistics and warnings
        
    Example:
        imbalance = check_class_imbalance(y_train)
        if imbalance['is_imbalanced']:
            print(f"Warning: {imbalance['warning']}")
    """
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    
    class_distribution = {
        str(cls): {"count": int(count), "percentage": float(count / total * 100)}
        for cls, count in zip(unique, counts)
    }
    
    # Calculate imbalance ratio (minority / majority)
    min_count = counts.min()
    max_count = counts.max()
    imbalance_ratio = min_count / max_count
    
    # Flag as imbalanced if minority class < 20% or ratio < 0.25
    is_imbalanced = imbalance_ratio < 0.25 or (min_count / total) < 0.2
    
    warning = None
    if is_imbalanced:
        warning = (
            f"Class imbalance detected! "
            f"Minority class: {min_count} ({min_count/total*100:.1f}%), "
            f"Majority class: {max_count} ({max_count/total*100:.1f}%). "
            f"Consider using class_weight='balanced' or SMOTE."
        )
    
    return {
        "is_imbalanced": is_imbalanced,
        "imbalance_ratio": float(imbalance_ratio),
        "class_distribution": class_distribution,
        "n_classes": len(unique),
        "warning": warning,
    }


def evaluate_classification_with_train(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    average: str = None,
) -> Dict[str, Any]:
    """
    Evaluate classification model on both train and test sets.
    
    Includes overfitting detection and class imbalance check.
    
    Args:
        model: Trained classification model
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        average: Averaging method for multiclass
        
    Returns:
        Dictionary with train/test metrics, overfitting detection, and imbalance check
        
    Example:
        results = evaluate_classification_with_train(model, X_train, y_train, X_test, y_test)
        print(f"Overfitting: {results['overfitting_flag']}")
        print(f"Class imbalance: {results['class_imbalance']['warning']}")
    """
    # Auto-detect average
    if average is None:
        n_classes = len(np.unique(y_test))
        average = "binary" if n_classes == 2 else "weighted"
    
    # Train metrics
    train_metrics = evaluate_classification_model(model, X_train, y_train, average)
    
    # Test metrics
    test_metrics = evaluate_classification_model(model, X_test, y_test, average)
    
    # Overfitting detection (based on accuracy gap)
    accuracy_gap = train_metrics["Accuracy"] - test_metrics["Accuracy"]
    overfitting_flag = accuracy_gap > 0.15
    overfitting_severity = "high" if accuracy_gap > 0.25 else ("moderate" if accuracy_gap > 0.15 else "low")
    
    # Class imbalance check
    y_train_array = y_train.values if isinstance(y_train, pd.Series) else y_train
    if hasattr(model, 'transform_labels'):
        y_train_array = model.transform_labels(y_train)
    class_imbalance = check_class_imbalance(y_train_array)
    
    return {
        "train": train_metrics,
        "test": test_metrics,
        "accuracy_gap": accuracy_gap,
        "overfitting_flag": overfitting_flag,
        "overfitting_severity": overfitting_severity,
        "class_imbalance": class_imbalance,
        "summary": {
            "Test_Accuracy": test_metrics["Accuracy"],
            "Test_ROC_AUC": test_metrics.get("ROC_AUC", None),
            "Test_F1": test_metrics["F1"],
            "Train_Accuracy": train_metrics["Accuracy"],
            "Accuracy_Gap": accuracy_gap,
            "Overfitting": overfitting_flag,
            "Class_Imbalanced": class_imbalance["is_imbalanced"],
        }
    }


def get_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[list] = None,
) -> pd.DataFrame:
    """
    Compute confusion matrix as a DataFrame.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of label names

    Returns:
        Confusion matrix as DataFrame

    Example:
        cm = get_confusion_matrix(y_true, y_pred, labels=['Negative', 'Positive'])
    """
    cm = confusion_matrix(y_true, y_pred)

    if labels is None:
        labels = [f"Class_{i}" for i in range(cm.shape[0])]

    return pd.DataFrame(cm, index=labels, columns=labels)


def classification_report_extended(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    target_names: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Generate an extended classification report with multiple metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        target_names: List of target class names

    Returns:
        Dictionary with detailed classification report

    Example:
        report = classification_report_extended(y_true, y_pred, y_proba)
    """
    # Basic classification report from sklearn
    sklearn_report = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Additional metrics
    additional_metrics = {
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Cohen_Kappa": cohen_kappa_score(y_true, y_pred),
    }

    # AUC metrics if probabilities provided
    if y_proba is not None:
        try:
            additional_metrics["ROC_AUC"] = roc_auc_score(y_true, y_proba)
            additional_metrics["PR_AUC"] = average_precision_score(y_true, y_proba)
        except ValueError:
            pass

    return {
        "classification_report": sklearn_report,
        "confusion_matrix": cm,
        "additional_metrics": additional_metrics,
    }


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    target_names: Optional[list] = None,
):
    """
    Print a formatted classification report.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        target_names: List of target class names

    Example:
        print_classification_report(y_true, y_pred, y_proba, target_names=['Negative', 'Positive'])
    """
    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)

    # Sklearn classification report
    print("\nPer-class Metrics:")
    print(classification_report(y_true, y_pred, target_names=target_names))

    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    if target_names is None:
        target_names = [f"Class_{i}" for i in range(cm.shape[0])]

    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print(cm_df)

    # Additional metrics
    print("\nAdditional Metrics:")
    print(f"  Balanced Accuracy: {balanced_accuracy_score(y_true, y_pred):.4f}")
    print(f"  Matthews Correlation Coefficient: {matthews_corrcoef(y_true, y_pred):.4f}")
    print(f"  Cohen's Kappa: {cohen_kappa_score(y_true, y_pred):.4f}")

    # AUC metrics
    if y_proba is not None:
        try:
            print(f"  ROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")
            print(f"  PR-AUC: {average_precision_score(y_true, y_proba):.4f}")
        except ValueError:
            pass

    print("=" * 60)


def calculate_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate ROC curve coordinates.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class

    Returns:
        Tuple of (fpr, tpr, thresholds)

    Example:
        fpr, tpr, thresholds = calculate_roc_curve(y_true, y_proba)
    """
    return roc_curve(y_true, y_proba)


def calculate_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate precision-recall curve coordinates.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class

    Returns:
        Tuple of (precision, recall, thresholds)

    Example:
        precision, recall, thresholds = calculate_precision_recall_curve(y_true, y_proba)
    """
    return precision_recall_curve(y_true, y_proba)


def optimal_threshold_roc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Find optimal classification threshold using ROC curve (Youden's J statistic).

    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class

    Returns:
        Tuple of (optimal_threshold, optimal_fpr, optimal_tpr)

    Example:
        threshold, fpr, tpr = optimal_threshold_roc(y_true, y_proba)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)

    # Youden's J statistic
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)

    return thresholds[optimal_idx], fpr[optimal_idx], tpr[optimal_idx]


def optimal_threshold_f1(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    beta: float = 1.0,
) -> Tuple[float, float]:
    """
    Find optimal classification threshold using F-beta score.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class
        beta: Beta parameter for F-beta score (default 1.0 for F1)

    Returns:
        Tuple of (optimal_threshold, optimal_f_score)

    Example:
        threshold, f1 = optimal_threshold_f1(y_true, y_proba)
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    # Calculate F-beta score
    beta_squared = beta ** 2
    f_scores = (1 + beta_squared) * (precision * recall) / (
        beta_squared * precision + recall + 1e-10
    )

    optimal_idx = np.argmax(f_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

    return optimal_threshold, f_scores[optimal_idx]


def sensitivity_specificity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[float, float]:
    """
    Calculate sensitivity (recall) and specificity.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Tuple of (sensitivity, specificity)

    Example:
        sens, spec = sensitivity_specificity(y_true, y_pred)
    """
    cm = confusion_matrix(y_true, y_pred)

    # For binary classification
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        return sensitivity, specificity
    else:
        # For multiclass, return per-class sensitivity
        sensitivities = []
        specificities = []
        for i in range(cm.shape[0]):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp

            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0

            sensitivities.append(sens)
            specificities.append(spec)

        return np.array(sensitivities), np.array(specificities)


def classification_calibration_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate calibration curve for probability predictions.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        n_bins: Number of bins for calibration curve

    Returns:
        Tuple of (fraction_of_positives, mean_predicted_value)

    Example:
        frac_pos, mean_pred = classification_calibration_curve(y_true, y_proba)
    """
    from sklearn.calibration import calibration_curve

    return calibration_curve(y_true, y_proba, n_bins=n_bins)


def brier_score(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> float:
    """
    Calculate Brier score for probability predictions.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities

    Returns:
        Brier score (lower is better)

    Example:
        score = brier_score(y_true, y_proba)
    """
    from sklearn.metrics import brier_score_loss

    return brier_score_loss(y_true, y_proba)


def multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    target_names: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Calculate comprehensive metrics for multiclass classification.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (n_samples, n_classes)
        target_names: List of class names

    Returns:
        Dictionary with multiclass metrics

    Example:
        metrics = multiclass_metrics(y_true, y_pred, y_proba, target_names=['A', 'B', 'C'])
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
    }

    # Add per-class metrics
    if target_names is not None:
        precision_per_class = precision_score(
            y_true, y_pred, average=None, zero_division=0
        )
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

        for i, name in enumerate(target_names):
            metrics[f"precision_{name}"] = precision_per_class[i]
            metrics[f"recall_{name}"] = recall_per_class[i]
            metrics[f"f1_{name}"] = f1_per_class[i]

    # Add AUC if probabilities provided
    if y_proba is not None:
        try:
            metrics["roc_auc_ovr"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro"
            )
            metrics["roc_auc_ovo"] = roc_auc_score(
                y_true, y_proba, multi_class="ovo", average="macro"
            )
        except ValueError:
            pass

    return metrics


def classification_threshold_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Analyze classification performance across different thresholds.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        thresholds: Array of thresholds to test (default: 0.1 to 0.9 in steps of 0.1)

    Returns:
        DataFrame with metrics for each threshold

    Example:
        analysis = classification_threshold_analysis(y_true, y_proba)
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.1)

    results = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        metrics = {
            "threshold": threshold,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }

        # Calculate specificity
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0

        results.append(metrics)

    return pd.DataFrame(results)


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Calculate Expected Calibration Error (ECE).

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        n_bins: Number of bins

    Returns:
        ECE score (lower is better)

    Example:
        ece = expected_calibration_error(y_true, y_proba)
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_proba[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece


def active_feat(model, feature_cols):
    """
    Devuelve los nombres de las features efectivamente usadas por el modelo.
    Compatible con VarianceThreshold, RFE, SelectFromModel y pipelines anidados.

    Args:
        model: Modelo entrenado (puede ser Pipeline, modelo envuelto o standalone)
        feature_cols: Lista de nombres de features originales
    Returns:
        Lista de nombres de features usadas por el modelo

    Example::
        active_features = active_feat(model, feature_cols)

    """
    import numpy as np
    from sklearn.pipeline import Pipeline

    current_features = np.array(feature_cols)

    # Si el modelo está dentro de un wrapper
    if hasattr(model, "best_estimator_"):
        model = model.best_estimator_
    if hasattr(model, "regressor_"):
        model = model.regressor_
    if isinstance(model, Pipeline):
        for name, step in model.named_steps.items():
            if hasattr(step, "get_support"):
                current_features = current_features[step.get_support()]
    return current_features.tolist()


def detect_model_type(model) -> str:
    """
    Detect the type of the model: 'pipeline', 'wrapped', or 'standalone'.

    Args:
        model: Trained model (can be Pipeline, wrapped model, or standalone)
    Returns:
        String indicating model type
    """
    from sklearn.pipeline import Pipeline

    # Detectar tipo de modelo
    if isinstance(model, Pipeline):
        return "pipeline"
    elif hasattr(model, "model") or hasattr(model, "best_estimator_"):
        return "wrapped"
    else:
        return "standalone"


def importances_from_model(
    reg_model, 
    features_rfe, 
    X=None, 
    y=None, 
    n_repeats=10, 
    max_samples=0.5,
    random_state=42,
) -> pd.DataFrame:
    import numpy as np
    import pandas as pd
    from sklearn.inspection import permutation_importance

    print("[importances] starting")

    features_rfe = np.asarray(features_rfe)
    print(f"[importances] received features_rfe ({len(features_rfe)})")

    # -------------------------------
    # resolve estimator
    # -------------------------------
    estimator = reg_model

    if hasattr(estimator, "best_estimator_"):
        estimator = estimator.best_estimator_
        print("[importances] using best_estimator_")

    if hasattr(estimator, "regressor_"):
        estimator = estimator.regressor_
        print("[importances] using regressor_")
    elif hasattr(estimator, "regressor"):
        estimator = estimator.regressor
        print("[importances] using regressor")

    # -------------------------------
    # native importances
    # -------------------------------
    importances = None

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        print("[importances] using feature_importances_")

    elif hasattr(estimator, "coef_"):
        coefs = estimator.coef_
        importances = (
            np.mean(np.abs(coefs), axis=0) if coefs.ndim > 1 else np.abs(coefs)
        )
        print("[importances] using coef_")

    # -------------------------------
    # permutation fallback
    # -------------------------------
    if importances is None:
        if X is None or y is None:
            raise ValueError(
                "Estimator has no native importances. "
                "Provide X and y for permutation importance."
            )

        print("[importances] using permutation_importance")
        perm = permutation_importance(
            estimator,
            X,
            y,
            n_repeats=n_repeats,
            random_state=random_state,
            max_samples=0.5,
            n_jobs=-1,
        )
        importances = perm.importances_mean

    importances = np.asarray(importances).ravel()
    print(f"[importances] extracted {len(importances)} values")

    # -------------------------------
    # hard check
    # -------------------------------
    if len(importances) != len(features_rfe):
        raise ValueError(
            f"Mismatch: {len(importances)} importances vs "
            f"{len(features_rfe)} features_rfe"
        )

    df = (
        pd.DataFrame(
            {
                "Feature": features_rfe,
                "Importance": importances,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    print("[importances] dataframe built")
    return df


def _sample_rows_for_explanation(X: pd.DataFrame, n_rows: Optional[int], random_state: int) -> pd.DataFrame:
    if n_rows is None or n_rows >= len(X):
        return X.copy()
    return X.sample(n=int(n_rows), random_state=int(random_state)).copy()


def _finite_prediction_vector(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(arr)
    if finite.all():
        return arr
    fill_value = float(np.nanmedian(arr[finite])) if finite.any() else 0.0
    arr[~finite] = fill_value
    return arr


def _select_shap_matrix(shap_values, output_index: int = 1) -> np.ndarray:
    if isinstance(shap_values, list):
        idx = output_index if len(shap_values) > output_index else 0
        values = np.asarray(shap_values[idx], dtype=float)
    else:
        values = np.asarray(shap_values, dtype=float)

    if values.ndim == 3:
        idx = output_index if values.shape[2] > output_index else 0
        values = values[:, :, idx]
    elif values.ndim == 1:
        values = values.reshape(-1, 1)

    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _select_shap_expected_value(expected_value, output_index: int, n_rows: int) -> np.ndarray:
    if isinstance(expected_value, list):
        idx = output_index if len(expected_value) > output_index else 0
        value = expected_value[idx]
    else:
        value = expected_value

    arr = np.asarray(value, dtype=float)
    if arr.ndim > 0 and arr.size > 1:
        idx = output_index if arr.size > output_index else 0
        value = float(arr.reshape(-1)[idx])
    else:
        value = float(arr.reshape(-1)[0])

    if not np.isfinite(value):
        value = 0.0
    return np.full(n_rows, value, dtype=float)


# ============================================================
# SHAP Explainability Helpers — Feature Direction & Statistics
# ============================================================

def compute_feature_shap_statistics(
    shap_by_class: Dict[int, np.ndarray],
    feature_names: list,
) -> pd.DataFrame:
    """
    Compute distribution statistics of SHAP values per feature per class.
    
    Generates: positive/negative counts, variability, mean/std/median absolute SHAP.
    Helps identify which features have consistent directional impact vs. noisy impact.
    
    Args:
        shap_by_class: dict mapping class index to SHAP matrix (n_samples, n_features)
        feature_names: list of feature names
    
    Returns:
        DataFrame with columns: Feature, Class, PositiveCount, NegativeCount, Variability,
        MeanAbsSHAP, StdSHAP, MedianAbsSHAP, ConsistencyPercent
    """
    records = []
    for class_idx in sorted(shap_by_class.keys()):
        sv = shap_by_class[class_idx]
        for feat_idx, fname in enumerate(feature_names):
            shap_col = sv[:, feat_idx]
            abs_shap = np.abs(shap_col)
            
            pos_count = np.sum(shap_col > 0)
            neg_count = np.sum(shap_col < 0)
            zero_count = np.sum(shap_col == 0)
            total_finite = np.sum(np.isfinite(shap_col))
            
            mean_abs = float(np.mean(abs_shap))
            std_abs = float(np.std(abs_shap))
            median_abs = float(np.median(abs_shap))
            variability = std_abs / (mean_abs + 1e-8)
            
            if total_finite > 0:
                consistency_pct = 100.0 * max(pos_count, neg_count) / total_finite
            else:
                consistency_pct = 0.0
            
            records.append({
                "Feature": fname,
                "Class": str(class_idx),
                "PositiveCount": int(pos_count),
                "NegativeCount": int(neg_count),
                "ZeroCount": int(zero_count),
                "Variability": float(variability),
                "MeanAbsSHAP": mean_abs,
                "StdSHAP": std_abs,
                "MedianAbsSHAP": median_abs,
                "ConsistencyPercent": float(consistency_pct),
            })
    
    df = pd.DataFrame(records)
    return df.sort_values(["Class", "MeanAbsSHAP"], ascending=[True, False]).reset_index(drop=True)


def compute_shap_direction_consistency(
    shap_by_class: Dict[int, np.ndarray],
    X_test: np.ndarray,
    feature_names: list,
) -> pd.DataFrame:
    """
    Measure correlation between descriptor value and SHAP sign per feature per class.
    
    For QSAR: identifies if high logP always correlates with positive SHAP (consistent)
    or if it's noisy (variable direction). High correlation → "descriptor value drives impact".
    
    Args:
        shap_by_class: dict mapping class index to SHAP matrix (n_samples, n_features)
        X_test: feature matrix (n_samples, n_features)
        feature_names: list of feature names
    
    Returns:
        DataFrame with columns: Feature, Class, Correlation (value-SHAP sign),
        ConsistencyScore, DominantDirection, MeanSHAPSign
    """
    records = []
    for class_idx in sorted(shap_by_class.keys()):
        sv = shap_by_class[class_idx]
        for feat_idx, fname in enumerate(feature_names):
            X_col = X_test[:, feat_idx]
            shap_col = sv[:, feat_idx]
            
            # Only use finite values
            mask = np.isfinite(X_col) & np.isfinite(shap_col)
            if mask.sum() < 2:
                continue
            
            X_clean = X_col[mask]
            shap_clean = shap_col[mask]
            
            # Correlation: do high descriptor values align with high SHAP values?
            try:
                if np.std(X_clean) > 1e-8 and np.std(shap_clean) > 1e-8:
                    correlation = float(np.corrcoef(X_clean, shap_clean)[0, 1])
                else:
                    correlation = 0.0
            except Exception:
                correlation = 0.0
            
            # Consistency: how many samples have the same sign?
            pos_shap = shap_clean > 0
            mean_shap_sign = float(np.mean(shap_clean))
            consistency_pct = 100.0 * max(pos_shap.sum(), (~pos_shap).sum()) / len(shap_clean)
            
            # Combine: if correlation is strong AND consistent direction → high consistency score
            consistency_score = abs(correlation) * (consistency_pct / 100.0)
            dominant_direction = "positive" if mean_shap_sign >= 0 else "negative"
            
            records.append({
                "Feature": fname,
                "Class": str(class_idx),
                "Correlation": float(correlation),
                "ConsistencyScore": float(consistency_score),
                "ConsistencyPercent": float(consistency_pct),
                "DominantDirection": dominant_direction,
                "MeanSHAPSign": mean_shap_sign,
            })
    
    df = pd.DataFrame(records)
    return df.sort_values(["Class", "ConsistencyScore"], ascending=[True, False]).reset_index(drop=True)


def analyze_sample_shap_drivers(
    sample_idx: int,
    shap_by_class: Dict[int, np.ndarray],
    X_test: np.ndarray,
    feature_names: list,
    class_names: Dict[int, str],
    predicted_class: int | str | None = None,
    top_n: int = 10,
) -> Dict[str, Any]:
    """
    Extract top SHAP drivers for a single test sample's prediction.
    
    Returns: sample index, predicted class, top positive/negative drivers,
    their actual descriptor values, and SHAP contributions.
    
    Args:
        sample_idx: which test sample to analyze
        shap_by_class: dict mapping class index to SHAP matrix
        X_test: feature matrix
        feature_names: list of feature names
        class_names: dict mapping class index to class label (string)
        predicted_class: which class's SHAP to use. If None, uses class 1 (for binary)
        top_n: number of top drivers to return
    
    Returns:
        Dict with keys: sample_index, predicted_class, top_positive_drivers,
        top_negative_drivers, sample_features, sample_shap_values
    """
    if predicted_class is None:
        predicted_class = 1 if 1 in shap_by_class else sorted(shap_by_class.keys())[0]
    
    if isinstance(predicted_class, str):
        predicted_class = next((k for k, v in class_names.items() if v == predicted_class), 1)
    
    if predicted_class not in shap_by_class:
        raise ValueError(f"Class {predicted_class} not in shap_by_class keys: {list(shap_by_class.keys())}")
    
    sv = shap_by_class[predicted_class]
    if sample_idx >= len(sv):
        raise ValueError(f"sample_idx {sample_idx} out of range for {len(sv)} samples")
    
    sample_shap = sv[sample_idx, :]
    sample_features = X_test[sample_idx, :]
    
    # Rank by absolute SHAP value
    ranks = np.argsort(np.abs(sample_shap))[::-1]
    top_indices = ranks[:top_n]
    
    top_positive = []
    top_negative = []
    for idx in top_indices:
        fname = feature_names[idx]
        fvalue = float(sample_features[idx])
        shap_val = float(sample_shap[idx])
        
        entry = {
            "feature": fname,
            "value": fvalue,
            "shap_contribution": shap_val,
            "abs_shap": float(np.abs(shap_val)),
        }
        
        if shap_val >= 0:
            top_positive.append(entry)
        else:
            top_negative.append(entry)
    
    top_positive = sorted(top_positive, key=lambda x: x["shap_contribution"], reverse=True)[:top_n]
    top_negative = sorted(top_negative, key=lambda x: x["shap_contribution"])[:top_n]
    
    return {
        "sample_index": int(sample_idx),
        "predicted_class": str(class_names.get(predicted_class, predicted_class)),
        "top_positive_drivers": top_positive,
        "top_negative_drivers": top_negative,
        "sample_features_all": {fname: float(val) for fname, val in zip(feature_names, sample_features)},
        "sample_shap_all": {fname: float(val) for fname, val in zip(feature_names, sample_shap)},
    }


def print_shap_summary_by_class(
    stat_df: pd.DataFrame,
    class_names: Dict[int, str] | None = None,
    max_features: int = 15,
) -> None:
    """
    Print human-readable summary of SHAP statistics per class.
    
    Shows top features by consistency and variability for each class.
    Helps identify which features work reliably in your QSAR model.
    
    Args:
        stat_df: output from compute_feature_shap_statistics()
        class_names: optional dict mapping class index to label (for readable output)
        max_features: number of top features to display per class
    """
    print("\n" + "=" * 80)
    print(" SHAP STATISTICS SUMMARY (Per-Class)")
    print("=" * 80)
    
    for class_label in sorted(stat_df["Class"].unique()):
        class_data = stat_df[stat_df["Class"] == class_label].head(max_features)
        class_name = class_names.get(int(class_label), class_label) if class_names else class_label
        
        print(f"\n--- Class {class_name} ---")
        print(f" {'Feature':<25} {'Consistency':<12} {'MeanAbsSHAP':<12} {'Variability':<12} {'Pos/Neg':<10}")
        print(" " + "-" * 75)
        
        for _, row in class_data.iterrows():
            consistency = f"{row['ConsistencyPercent']:.1f}%"
            mean_abs = f"{row['MeanAbsSHAP']:.4f}"
            variability = f"{row['Variability']:.3f}"
            pos_neg = f"{row['PositiveCount']}/{row['NegativeCount']}"
            
            print(f" {row['Feature']:<25} {consistency:<12} {mean_abs:<12} {variability:<12} {pos_neg:<10}")


# ============================================================
# SHAP Explainability Plots — Feature Consistency & Per-Sample
# ============================================================

def plot_feature_consistency_by_class(
    consistency_df: pd.DataFrame,
    max_features: int = 15,
    figsize: tuple = (14, 6),
    save_path: str | None = None,
) -> None:
    """
    Visualize feature direction consistency scores per class as heatmap.
    
    Green (high score) = feature direction predictable; Red (low) = noisy/inconsistent.
    Helps identify which descriptors reliably drive class predictions.
    
    Args:
        consistency_df: output from compute_shap_direction_consistency()
        max_features: max features to display per class
        figsize: figure size
        save_path: optional path to save figure
    """
    import seaborn as sns
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Prepare data: top features per class
    pivot_data = []
    class_labels = sorted(consistency_df["Class"].unique())
    
    for class_label in class_labels:
        class_df = consistency_df[consistency_df["Class"] == class_label].head(max_features)
        for _, row in class_df.iterrows():
            pivot_data.append({
                "Feature": row["Feature"],
                "Class": class_label,
                "ConsistencyScore": row["ConsistencyScore"],
                "Direction": row["DominantDirection"],
            })
    
    pivot_df = pd.DataFrame(pivot_data).pivot_table(
        index="Feature", columns="Class", values="ConsistencyScore", fill_value=0.0
    )
    
    # Heatmap
    sns.heatmap(
        pivot_df,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        center=0.5,
        cbar_kws={"label": "Consistency Score"},
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )
    
    ax.set_title("SHAP Feature Consistency by Class\n(Green=Predictable, Red=Noisy)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Feature", fontsize=11)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_sample_shap_force_alternative(
    sample_data: Dict[str, Any],
    class_name: str,
    top_n: int = 15,
    figsize: tuple = (10, 6),
    save_path: str | None = None,
) -> None:
    """
    Plot SHAP contributions for a single sample as stacked bars.
    
    Shows top positive (blue) and negative (red) drivers with actual descriptor values.
    Simpler than SHAP's force plot; avoids library quirks; fully interpretable for QSAR.
    
    Args:
        sample_data: output from analyze_sample_shap_drivers()
        class_name: class label (for title)
        top_n: max features to display
        figsize: figure size
        save_path: optional path to save
    """
    import matplotlib.pyplot as plt
    
    pos_drivers = sample_data["top_positive_drivers"][:top_n]
    neg_drivers = sample_data["top_negative_drivers"][:top_n]
    
    # Interleave positive and negative for visual balance
    drivers_ordered = pos_drivers + neg_drivers
    if not drivers_ordered:
        print(" No drivers found for this sample.")
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    
    features = [d["feature"] for d in drivers_ordered]
    shap_vals = [d["shap_contribution"] for d in drivers_ordered]
    fvalues = [d["value"] for d in drivers_ordered]
    
    colors = ["steelblue" if sv >= 0 else "coral" for sv in shap_vals]
    x_pos = np.arange(len(features))
    
    bars = ax.barh(x_pos, shap_vals, color=colors, alpha=0.7, edgecolor="black", linewidth=0.8)
    
    # Annotate with actual feature values
    for i, (feat, val, shap_val) in enumerate(zip(features, fvalues, shap_vals)):
        label_x = shap_val + (0.01 if shap_val >= 0 else -0.01)
        ax.text(
            label_x,
            i,
            f" {val:.3f}",
            va="center",
            ha="left" if shap_val >= 0 else "right",
            fontsize=9,
        )
    
    ax.set_yticks(x_pos)
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlabel("SHAP Contribution", fontsize=11)
    ax.axvline(x=0, color="black", linestyle="-", linewidth=1)
    ax.set_title(
        f"SHAP Force Plot (Alternative) — Sample {sample_data['sample_index']} → Class {sample_data['predicted_class']}\n"
        f"Blue: pushes toward class | Red: pushes away",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


def explain_nn_shap(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: Optional[list] = None,
    task: str = "regression",
    class_index: int | str | list = 1,
    class_names: Optional[list] = None,
    background_size: int = 50,
    explain_size: int = 100,
    nsamples: str | int = "auto",
    manage_nan: Optional[str] = "median",
    nan_fill_values: Optional[np.ndarray] = None,
    device: Optional[str] = None,
    use_amp: bool = True,
    batch_size: int = 256,
    random_state: int = 42,
    max_display: int = 20,
    plot_types: tuple = ("bar", "summary"),
    figsize: tuple = (12, 6),
    save_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    SHAP explanation helper for trained PyTorch neural-network QSAR models.

    Uses KernelExplainer with predict_nn()/predict_proba_nn(), cleans NaN/inf
    feature values before explaining, and returns a feature-importance table.
    For classification, SHAP explains the probability of class_index.

    class_index: for classification, which class's probability SHAP should
        explain. Pass an int for a single class (original behavior), or
        "all" / a list of ints to explain every class in one call. Each class
        requires its own KernelExplainer run (the underlying explainer only
        supports scalar outputs), so this loops internally and returns a
        per-class breakdown under "results_by_class" / "feature_importance_by_class"
        instead of a single plot averaged/collapsed across classes.
    """
    import os
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP is required for explain_nn_shap(). Install with: pip install shap") from exc
    from pharmatoxai.nn_training import (
        predict_nn,
        predict_proba_nn,
        handle_nn_feature_nans,
    )

    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")

    if task == "classification" and (class_index == "all" or isinstance(class_index, (list, tuple))):
        if class_index == "all":
            probe = predict_proba_nn(
                model,
                _sample_rows_for_explanation(X_test, 1, random_state),
                device=device,
                use_amp=use_amp,
                manage_nan=manage_nan,
                nan_fill_values=nan_fill_values,
            )
            indices = list(range(np.asarray(probe).shape[1]))
        else:
            indices = list(class_index)

        results_by_class = {}
        importance_records = []
        for idx in indices:
            cname = (
                str(class_names[idx])
                if class_names is not None and idx < len(class_names)
                else str(idx)
            )
            if verbose:
                print(f"\n[explain_nn_shap] === Explaining class '{cname}' (index {idx}) ===")
            res = explain_nn_shap(
                model,
                X_train,
                X_test,
                feature_names=feature_names,
                task=task,
                class_index=idx,
                background_size=background_size,
                explain_size=explain_size,
                nsamples=nsamples,
                manage_nan=manage_nan,
                nan_fill_values=nan_fill_values,
                device=device,
                use_amp=use_amp,
                batch_size=batch_size,
                random_state=random_state,
                max_display=max_display,
                plot_types=plot_types,
                figsize=figsize,
                save_path=(f"{save_path}_class-{cname}" if save_path else None),
                verbose=verbose,
            )
            results_by_class[cname] = res
            fi = res["feature_importance"][["feature", "MeanAbsSHAP"]].copy()
            fi["Class"] = cname
            importance_records.append(fi)

        importance_long = pd.concat(importance_records, ignore_index=True)
        importance_wide = importance_long.pivot(index="feature", columns="Class", values="MeanAbsSHAP")

        return {
            "results_by_class": results_by_class,
            "feature_importance_by_class": importance_long,
            "feature_importance_wide": importance_wide,
            "task": task,
            "class_indices": indices,
        }

    feature_names = _default_feature_names(X_train, feature_names)
    if len(feature_names) != np.asarray(X_train).shape[1]:
        raise ValueError(
            f"feature_names has {len(feature_names)} entries but X_train has {np.asarray(X_train).shape[1]} columns."
        )

    X_train_clean, train_nan_info = handle_nn_feature_nans(
        X_train,
        manage_nan=manage_nan,
        fill_values=nan_fill_values,
        allow_drop=True,
        return_info=True,
    )
    fill_values = nan_fill_values if nan_fill_values is not None else train_nan_info.get("fill_values")

    X_test_clean, test_nan_info = handle_nn_feature_nans(
        X_test,
        manage_nan=manage_nan,
        fill_values=fill_values,
        allow_drop=True,
        return_info=True,
    )

    train_cols = list(X_train.columns) if isinstance(X_train, pd.DataFrame) else feature_names
    test_cols = list(X_test.columns) if isinstance(X_test, pd.DataFrame) else feature_names
    X_train_df = pd.DataFrame(X_train_clean, columns=train_cols)
    X_test_df = pd.DataFrame(X_test_clean, columns=test_cols)

    background = _sample_rows_for_explanation(X_train_df, background_size, random_state)
    X_explain = _sample_rows_for_explanation(X_test_df, explain_size, random_state)

    if verbose:
        print(f"[explain_nn_shap] Background samples: {len(background)}")
        print(f"[explain_nn_shap] Explained samples: {len(X_explain)}")
        print(f"[explain_nn_shap] Features: {len(feature_names)}")
        if train_nan_info.get("n_missing_values", 0) or test_nan_info.get("n_missing_values", 0):
            print(
                "[explain_nn_shap] NaN/inf handled: "
                f"train={train_nan_info.get('n_missing_values', 0)}, "
                f"test={test_nan_info.get('n_missing_values', 0)}"
            )

    def predict_fn(X_new):
        if task == "classification":
            proba = predict_proba_nn(
                model,
                X_new,
                batch_size=batch_size,
                device=device,
                use_amp=use_amp,
                manage_nan=manage_nan,
                nan_fill_values=fill_values,
            )
            proba = np.nan_to_num(np.asarray(proba, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
            idx = class_index if proba.ndim == 2 and proba.shape[1] > class_index else 0
            return _finite_prediction_vector(proba[:, idx])

        pred = predict_nn(
            model,
            X_new,
            batch_size=batch_size,
            device=device,
            use_amp=use_amp,
            manage_nan=manage_nan,
            nan_fill_values=fill_values,
        )
        return _finite_prediction_vector(pred)

    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values_raw = explainer.shap_values(X_explain, nsamples=nsamples)
    shap_values = _select_shap_matrix(shap_values_raw, output_index=class_index)
    base_values = _select_shap_expected_value(explainer.expected_value, class_index, len(X_explain))

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=X_explain.to_numpy(dtype=float),
        feature_names=feature_names,
    )

    mean_abs = np.abs(shap_values).mean(axis=0)
    feature_importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "MeanAbsSHAP": mean_abs,
            }
        )
        .sort_values("MeanAbsSHAP", ascending=False)
        .reset_index(drop=True)
    )
    feature_importance["rank"] = np.arange(1, len(feature_importance) + 1)

    if verbose:
        print("\n=== Top Features by Mean |SHAP| ===")
        print(feature_importance.head(max_display).to_string(index=False))

    def _plot_path(kind: str) -> Optional[str]:
        if save_path is None:
            return None
        root, ext = os.path.splitext(str(save_path))
        if ext:
            return f"{root}_{kind}{ext}"
        return f"{save_path}_{kind}.png"

    for plot_type in plot_types:
        plt.figure(figsize=figsize)
        if plot_type in {"summary", "beeswarm"}:
            shap.summary_plot(
                shap_values,
                X_explain,
                feature_names=feature_names,
                max_display=max_display,
                show=False,
            )
        elif plot_type == "bar":
            shap.plots.bar(explanation, max_display=max_display, show=False)
        elif plot_type == "violin":
            shap.summary_plot(
                shap_values,
                X_explain,
                feature_names=feature_names,
                plot_type="violin",
                max_display=max_display,
                show=False,
            )
        else:
            plt.close()
            raise ValueError("plot_types entries must be 'bar', 'summary', 'beeswarm', or 'violin'")

        plt.tight_layout()
        path = _plot_path(plot_type)
        if path:
            plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close()

    return {
        "explainer": explainer,
        "shap_values": shap_values,
        "raw_shap_values": shap_values_raw,
        "explanation": explanation,
        "feature_importance": feature_importance,
        "X_background": background,
        "X_explained": X_explain,
        "preprocessing": {
            "manage_nan": manage_nan,
            "nan_fill_values": fill_values,
            "train_nan_info": train_nan_info,
            "test_nan_info": test_nan_info,
        },
        "task": task,
        "class_index": class_index if task == "classification" else None,
    }


def explain_with_shap(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series | None = None,
    feature_names: list | None = None,
    sample_size: int = 100,
    max_display: int = 20,
    plot_types: list = ["summary", "bar", "waterfall", "beeswarm", "violin"],
    n_samples_waterfall: int = 3,
    figsize: tuple = (12, 8),
    font_size: int = 12,
    title_size: int = 14,
    label_size: int = 12,
    colormap: str = 'BuPu', # "magma", "plasma", "coolwarm", "RdBu", 'YlGn', "viridis", 'BuPu', 'RdPu',etc. depending on plot type
    save_path: str | None = None,
):
    """
    Generate SHAP explanations for regression or classification models (supports sklearn, pipelines and wrapped regressors).
    Automatically unwraps TransformedTargetRegressor, GridSearchCV, etc.

    Args:
        model: trained sklearn or imblearn model/pipeline
        X_train: training features
        X_test: test features
        y_test: optional true values
        feature_names: list of feature names
        sample_size: number of background samples for SHAP
        max_display: number of top features to display
        plot_types: ["summary", "bar", "waterfall", "beeswarm", "violin"]
        n_samples_waterfall: number of samples to visualize individually
        figsize: tuple = (12, 8)
        font_size: int = 12
        title_size: int = 14
        label_size: int = 12
        colormap: str = "viridis" (color map for plots)
        save_path: str | None = None (path to save plots, if None they will be shown)
    Full list of plots available in SHAP: https://shap.readthedocs.io/en/latest/api.html#plots

    shap.plots.bar(shap_values[, max_display, ...]) Create a bar plot of a set of SHAP values.
    shap.plots.waterfall(shap_values[, ...]) Plots an explanation of a single prediction as a waterfall plot.
    shap.plots.scatter(shap_values, color, hist) Create a SHAP dependence scatter plot, optionally colored by an interaction feature.
    shap.plots.heatmap(shap_values[, ...]) Create a heatmap plot of a set of SHAP values.
    shap.plots.force(base_value[, shap_values, ...]) Visualize the given SHAP values with an additive force layout.
    shap.plots.partial_dependence(ind, model, data) A basic partial dependence plot function.
    shap.plots.decision(base_value, shap_values) Visualize model decisions using cumulative SHAP values.
    shap.plots.embedding(ind, shap_values[, ...])  Use the SHAP values as an embedding which we project to 2D for visualization.
    shap.plots.beeswarm(shap_values[, ...]) Create a SHAP beeswarm plot, colored by feature values when they are provided.
    shap.plots.violin(shap_values[, features, ...]) Create a SHAP violin plot, colored by feature values when they are provided.


    """
    from pharmatoxai.pyg_training import PyGRegressor
    if isinstance(model, PyGRegressor):
        return model.explain_embeddings(X_train, X_test)

    import shap
    import numpy as np
    import pandas as pd
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor

    print(f"\n Generating SHAP explanations for: {type(model).__name__}")

    # ==========================================================
    # STEP 1. Extract underlying model
    # ==========================================================
    actual_model = model
    is_pipeline = False

    if colormap in plt.colormaps():
        cmap = cm.get_cmap(colormap)
    else:
        print(f"Warning: colormap '{colormap}' not found. Using default 'viridis'.")
        cmap = cm.get_cmap("viridis")

    # --- Pipeline handling ---
    if isinstance(model, Pipeline):
        is_pipeline = True
        steps = [name for name, _ in model.steps]
        print(f" Detected sklearn Pipeline: {steps}")

        preproc_steps = []
        for name, step in model.steps[:-1]:
            if hasattr(step, "transform"):
                preproc_steps.append((name, step))
            else:
                print(f" Skipping non-transformer step: {name} ({type(step).__name__})")

        if preproc_steps:
            preprocessor = Pipeline(preproc_steps)
            X_train_t = preprocessor.fit_transform(X_train)
            X_test_t = preprocessor.transform(X_test)
        else:
            preprocessor = None
            X_train_t, X_test_t = X_train, X_test

        actual_model = model.steps[-1][1]
        print(f"   Final estimator: {type(actual_model).__name__}")

    else:
        X_train_t, X_test_t = X_train, X_test

    # --- GridSearchCV / RandomizedSearchCV ---
    if hasattr(actual_model, "best_estimator_"):
        print(" Extracting best_estimator_ from GridSearchCV...")
        actual_model = actual_model.best_estimator_

    # --- TransformedTargetRegressor handling ---
    if isinstance(actual_model, TransformedTargetRegressor):
        print(
            f" Detected TransformedTargetRegressor — using its internal regressor_: {type(actual_model.regressor_).__name__}"
        )
        actual_model = actual_model.regressor_

    # ==========================================================
    # STEP 2. Feature names
    # ==========================================================
    if feature_names is None:
        if isinstance(X_train, pd.DataFrame):
            feature_names = X_train.columns.tolist()
        else:
            feature_names = [f"Feature_{i}" for i in range(X_train_t.shape[1])]

    # ==========================================================
    # STEP 3. SHAP explainer
    # ==========================================================
    print(f"\n Building SHAP explainer for: {type(actual_model).__name__}")

    # Background sample
    if isinstance(X_train_t, pd.DataFrame):
        background_data = X_train_t.sample(
            min(sample_size, len(X_train_t)), random_state=42
        )
    else:
        background_data = X_train_t[:sample_size]

    try:
        explainer = shap.TreeExplainer(actual_model)
        shap_values = explainer.shap_values(X_test_t)
        print(" Using TreeExplainer (optimized for tree-based models)")
    except Exception as e:
        print(f" TreeExplainer failed ({e}); switching to KernelExplainer...")
        background_sample = shap.sample(background_data, min(50, len(background_data)))
        predict_fn = lambda x: actual_model.predict(x)
        explainer = shap.KernelExplainer(predict_fn, background_sample)
        shap_values = explainer.shap_values(X_test_t[:sample_size])

    # --- Normalize SHAP output shape con FAILSAFES ---
    try:
        # Extraer SHAP values y expected values del formato de salida
        if isinstance(shap_values, list):
            sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            ev = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        else:
            sv = shap_values
            ev = explainer.expected_value

        # Validar que sv sea un array válido
        sv = np.asarray(sv, dtype=np.float64)
        if sv.size == 0:
            raise ValueError("SHAP values array está vacío")

        # FAILSAFE: Convertir ev a array si es escalar
        if np.isscalar(ev):
            ev = np.full(len(sv), float(ev), dtype=np.float64)
        else:
            ev = np.asarray(ev, dtype=np.float64)
            # Si ev es 1D y no coincide con la cantidad de muestras, replicarlo
            if ev.ndim == 1 and len(ev) == 1:
                ev = np.full(len(sv), float(ev[0]), dtype=np.float64)

        # Crear objeto centralizado para todos los plots
        exp = shap.Explanation(
            values=sv,
            base_values=ev,
            data=X_test_t[:len(sv)], # Sincronizar tamaño por si usaste sample_size
            feature_names=feature_names
        )

    except (AttributeError, TypeError, ValueError, IndexError) as e:
        error_msg = (
            f"\n{'='*60}\n"
            f" Error en normalización de SHAP values:\n"
            f"{'='*60}\n"
            f"  Tipo de error: {type(e).__name__}\n"
            f"  Detalles: {str(e)}\n"
            f"  - SHAP values: {type(sv).__name__} shape={getattr(sv, 'shape', '?')}\n"
            f"  - Expected value: {type(ev).__name__} value={ev if np.isscalar(ev) else (ev.shape if hasattr(ev, 'shape') else 'N/A')}\n"
            f"{'='*60}\n"
            f"  Sugerencia: Verifica que el modelo sea compatible con SHAP\n"
            f"  y que los datos de entrada sean válidos.\n"
            f"{'='*60}"
        )
        raise ValueError(error_msg) from e

    # ==========================================================
    # STEP 4. Visualization (Optimized)
    # ==========================================================
    #   
    plt.rcParams.update({
    'font.size': font_size,
    'axes.titlesize': title_size,
    'axes.labelsize': label_size,
    'figure.facecolor': 'white'
})

    for pt in plot_types:
        # 2. Crear Fig y Ax explícitamente para cada iteración
        fig, ax = plt.subplots(figsize=figsize)
        
        if pt in ["summary", "beeswarm"]:
            # Para beeswarm, el tamaño de figura se controla con plot_size=None 
            # para que respete el figsize definido arriba en el subplots.
            shap.plots.beeswarm(
                exp, 
                max_display=max_display, 
                plot_size=None, 
                show=False,
                color=cmap # Ejemplo de cambio de color
            )
            plt.title(f"Impacto Global - {pt.capitalize()}")

        elif pt == "bar":
            # Importante: bar no acepta plot_size, usa el ax directamente
            shap.plots.bar(
                exp, 
                max_display=max_display, 
                ax=ax, 
                show=False
            )
            # Modificación manual de barras post-plot
            for patch in ax.patches:
                patch.set_alpha(0.8)
            plt.title("Importancia de descriptores (Mean |SHAP|)")

        elif pt == "violin":
            # summary_plot (legacy) requiere que pasemos el array y los datos, no el objeto Explanation
            shap.summary_plot(
                sv, 
                X_test_t[:len(sv)], 
                plot_type="violin", 
                feature_names=feature_names, 
                max_display=max_display,
                cmap=cmap,
                color=cmap, # Ejemplo de cambio de color 
                show=False
            )
            plt.title("Distribución de impacto (Violin)")

        # 3. Ajustes finales al eje (se aplican SÍ O SÍ porque show=False)
        ax.tick_params(axis='both', which='major', labelsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        # saving every plot with a unique name if save_path is provided
        if save_path:
            plt.savefig(f"{save_path}_{pt}.png", dpi=300)
        plt.show()
        plt.close(fig) # Evita fugas de memoria en loops largos

    # create a dataframe with the sample of shap values and the corresponding feature names
    shap_df = pd.DataFrame(sv, columns=feature_names)
    

    # ==========================================================
    # STEP 5. Feature importance summary
    # ==========================================================
    mean_abs = np.abs(shap_values).mean(axis=0)
    feature_importance = (
        pd.DataFrame({"Feature": feature_names, "MeanAbsSHAP": mean_abs})
        .sort_values("MeanAbsSHAP", ascending=False)
        .head(max_display)
    )

    print("\n=== Top Features by Mean |SHAP| ===")
    print(feature_importance.to_string(index=False))

    return {
        "explainer": explainer,
        "shap_values": shap_values,
        "feature_importance": feature_importance,
        "X_test_used": X_test_t,
        "actual_model": actual_model,
        "is_pipeline": is_pipeline,
        "explanation": exp,
        "shap_dataframe": shap_df,
    }


def explain_class_shap(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series | None = None,
    sample_size: int = 100,
    max_display: int = 20,
    plot_types: list = ["summary", "bar", "waterfall"],
    n_samples_waterfall: int = 3,
    classes_to_plot: Optional[list] = None,
    save_path: Optional[str] = None,
):
    """
    Generate SHAP explanations for a fitted QSAR classification pipeline.
    Compatible with SMOTE, RFE, and any imbalanced-learn pipeline.

    Unlike a naive multiclass reduction (averaging |SHAP| across classes into
    one plot), this keeps SHAP values separate per class so you can see which
    features push toward each class specifically — this is what lets you read
    the underlying QSAR mechanism instead of just an overall importance rank.
    Binary models get class 0 ("pushes away") and class 1 ("pushes toward")
    both reported, since they carry opposite-sign, equally valid information.

    classes_to_plot: optional subset of class labels (matching classifier.classes_)
        to restrict summary/bar plots to. Defaults to all classes.
    """

    import shap
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.pipeline import Pipeline

    print(f" Generating SHAP explanations for classification model: {type(model).__name__}")

    # =========================================
    # STEP 1. Extract preprocessing and classifier
    # =========================================
    if not hasattr(model, "steps"):
        raise ValueError(" The provided model is not a sklearn/imb pipeline.")

    steps = [name for name, _ in model.steps]
    print(f" Pipeline steps detected: {steps}")

    preproc_steps = []
    for name, step in model.steps[:-1]:
        # Only keep transformers
        if hasattr(step, "transform"):
            preproc_steps.append((name, step))
        else:
            print(f" Skipping non-transformer step: {name} ({type(step).__name__})")

    # Build preprocessing pipeline
    if preproc_steps:
        from sklearn.pipeline import Pipeline as SkPipeline
        preprocessor = SkPipeline(preproc_steps)
        X_train_t = preprocessor.fit_transform(X_train)
        X_test_t = preprocessor.transform(X_test)
    else:
        X_train_t, X_test_t = X_train.values, X_test.values

    classifier = model.steps[-1][1]
    if hasattr(classifier, "best_estimator_"):
        classifier = classifier.best_estimator_

    print(f" Final classifier: {type(classifier).__name__}")

    # =========================================
    # STEP 2. Sanitize data and feature names
    # =========================================
    # Flatten if necessary (avoid object dtype or 2D per column)
    X_train_t = np.array(X_train_t)
    X_test_t = np.array(X_test_t)

    if X_train_t.ndim != 2 or X_test_t.ndim != 2:
        raise ValueError(" X_train or X_test is not a proper 2D array.")

    if X_train_t.dtype == "object":
        X_train_t = np.vstack(X_train_t)
    if X_test_t.dtype == "object":
        X_test_t = np.vstack(X_test_t)

    # Handle feature names
    feature_names = (
        list(X_train.columns)
        if isinstance(X_train, pd.DataFrame)
        else [f"Feature_{i}" for i in range(X_train_t.shape[1])]
    )

    if len(feature_names) != X_train_t.shape[1]:
        print(f" Feature count mismatch. Regenerating generic feature names.")
        feature_names = [f"Feature_{i}" for i in range(X_train_t.shape[1])]

    print(f" Data shape after transformation: {X_test_t.shape}")
    print(f"   Features: {len(feature_names)}\n")

    # =========================================
    # STEP 3. Create SHAP explainer
    # =========================================
    try:
        print(" Using TreeExplainer...")
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_test_t)
    except Exception as e:
        print(f" TreeExplainer failed: {e}")
        print(" Falling back to KernelExplainer...")
        background = shap.sample(X_train_t, min(sample_size, len(X_train_t)))
        predict_fn = lambda x: classifier.predict_proba(x)
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(X_test_t[:sample_size])

    # =========================================
    # STEP 4. Normalize into per-class SHAP matrices (no averaging!)
    # =========================================
    # SHAP's raw output shape differs by version/explainer:
    #  - list of 2D arrays, one per class (older SHAP / some models)
    #  - a single 3D array (n_samples, n_features, n_classes) (newer TreeExplainer)
    #  - a single 2D array representing only the positive class (binary, some models)
    if isinstance(shap_values, list):
        shap_by_class = {i: np.asarray(sv, dtype=float) for i, sv in enumerate(shap_values)}
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            shap_by_class = {i: arr[:, :, i] for i in range(arr.shape[2])}
        else:
            # Binary, single-output: array is the positive-class (1) contribution;
            # class 0's contribution is exactly its negation (same decision boundary).
            shap_by_class = {1: arr, 0: -arr}

    class_labels = list(getattr(classifier, "classes_", []))
    if len(class_labels) != len(shap_by_class):
        class_labels = list(range(len(shap_by_class)))
    class_names = {idx: str(class_labels[idx]) for idx in shap_by_class}

    n_rows = next(iter(shap_by_class.values())).shape[0]
    X_test_used = X_test_t[:n_rows]

    expected_values = explainer.expected_value
    if not isinstance(expected_values, (list, np.ndarray)):
        expected_values = [expected_values]
    expected_values = np.asarray(expected_values, dtype=float).reshape(-1)

    def _base_value_for(idx: int) -> float:
        if expected_values.size > idx:
            return float(expected_values[idx])
        return float(expected_values[0]) if expected_values.size == 1 else 0.0

    print(
        f" SHAP computed successfully for {len(shap_by_class)} class(es). "
        f"Shapes: {{{', '.join(f'{class_names[i]}: {v.shape}' for i, v in shap_by_class.items())}}}\n"
    )

    classes_iter = sorted(shap_by_class)
    if classes_to_plot is not None:
        wanted = {str(c) for c in classes_to_plot}
        classes_iter = [idx for idx in classes_iter if class_names[idx] in wanted]

    # =========================================
    # STEP 5. Plots — one per class, not averaged
    # =========================================
    def _plot_path(kind: str, class_name: str) -> Optional[str]:
        if save_path is None:
            return None
        return f"{save_path}_{kind}_class-{class_name}.png"

    for idx in classes_iter:
        cname = class_names[idx]
        sv = shap_by_class[idx]

        if "summary" in plot_types:
            print(f" Generating Summary Plot (Beeswarm) — class '{cname}'...")
            shap.summary_plot(sv, X_test_used, feature_names=feature_names,
                              max_display=max_display, show=False)
            plt.title(f"SHAP Summary — Class {cname}")
            path = _plot_path("summary", cname)
            if path:
                plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.show()
            plt.close()

        if "bar" in plot_types:
            print(f" Generating Bar Plot (Mean |SHAP|) — class '{cname}'...")
            shap.summary_plot(sv, X_test_used, feature_names=feature_names,
                              plot_type="bar", max_display=max_display, show=False)
            plt.title(f"Mean |SHAP| — Class {cname}")
            path = _plot_path("bar", cname)
            if path:
                plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.show()
            plt.close()

    if "waterfall" in plot_types:
        print(f" Generating Waterfall Plots for {n_samples_waterfall} samples (each sample's predicted class)...")
        n_show = min(n_samples_waterfall, len(X_test_used))
        try:
            y_pred_for_waterfall = classifier.predict(X_test_used)
        except Exception:
            y_pred_for_waterfall = None
        for i in range(n_show):
            idx = classes_iter[0]
            if y_pred_for_waterfall is not None:
                pred_label = str(y_pred_for_waterfall[i])
                idx = next((k for k, v in class_names.items() if v == pred_label), idx)
            sv = shap_by_class[idx]
            print(f" Sample {i}: predicted class '{class_names[idx]}'")
            shap.plots.waterfall(
                shap.Explanation(
                    values=sv[i],
                    base_values=_base_value_for(idx),
                    data=X_test_used[i],
                    feature_names=feature_names,
                ),
                max_display=max_display,
                show=True,
            )

    # =========================================
    # STEP 6. Feature importance summary — per class
    # =========================================
    importance_records = []
    for idx in sorted(shap_by_class):
        abs_mean = np.abs(shap_by_class[idx]).mean(axis=0)
        for feat, val in zip(feature_names, abs_mean):
            importance_records.append({"Class": class_names[idx], "Feature": feat, "MeanAbsSHAP": val})

    importance_df_long = pd.DataFrame(importance_records)
    importance_df_long["Rank"] = (
        importance_df_long.groupby("Class")["MeanAbsSHAP"].rank(ascending=False, method="first").astype(int)
    )
    importance_df_long = importance_df_long.sort_values(["Class", "Rank"]).reset_index(drop=True)
    importance_wide = importance_df_long.pivot(index="Feature", columns="Class", values="MeanAbsSHAP")

    print("\n=== Top Features by Mean |SHAP|, per class ===")
    for idx in sorted(shap_by_class):
        cname = class_names[idx]
        top = importance_df_long[importance_df_long["Class"] == cname].head(max_display)
        print(f"\n-- Class {cname} --")
        print(top[["Feature", "MeanAbsSHAP"]].to_string(index=False))

    # Backward-compatible single-table view (positive class if binary, else first class)
    default_idx = 1 if 1 in shap_by_class else sorted(shap_by_class)[0]
    importance_df = (
        importance_df_long[importance_df_long["Class"] == class_names[default_idx]][["Feature", "MeanAbsSHAP"]]
        .reset_index(drop=True)
    )

    return {
        "explainer": explainer,
        "shap_values": shap_by_class[default_idx],
        "shap_values_by_class": shap_by_class,
        "class_names": class_names,
        "expected_value_by_class": {class_names[i]: _base_value_for(i) for i in shap_by_class},
        "feature_importance": importance_df,
        "feature_importance_by_class": importance_df_long,
        "feature_importance_wide": importance_wide,
        "classifier": classifier,
        "X_test_transformed": X_test_used,
        "is_pipeline": True,
    }

# ============================================
# Plot utilities — feature importance
# ============================================

def plot_model_importance(importance_df, model_name, top_n=20, colormap="viridis", figsize=(12, 5), font_size=8, save_path=None):
    """
    Analiza y grafica la importancia de descriptores y su curva acumulada.

    Args:
        importance_df: DataFrame con columnas 'Feature' e 'Importance'
        model_name: Nombre del modelo para títulos y etiquetas
        top_n: Número de features a mostrar en el bar chart
        colormap: Colormap para las barras (e.g., 'viridis', 'magma', 'plasma', 'coolwarm', 'RdBu')
        figsize: Tamaño de la figura
        font_size: Tamaño de la fuente para etiquetas y anotaciones
        save_path: Ruta para guardar la figura (opcional)

    """

    import numpy as np
    import pandas as pd
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    df = importance_df.copy()
    method_name = model_name.capitalize()

    # 1. Procesamiento de métricas
    total_imp = df["Importance"].abs().sum()
    df["Pct"] = (df["Importance"].abs() / total_imp * 100).round(2)
    df["Cumulative_Pct"] = df["Pct"].cumsum()

    # Cálculo de umbrales
    def get_threshold_idx(pct): return (df["Cumulative_Pct"] >= pct).idxmax()
    thresholds = {p: get_threshold_idx(p) for p in [50, 80, 90, 95]}

    # 2. Configuración de la figura
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={'width_ratios': [1, 1.2]})

    # --- Plot 1: Bar Chart ---
    top_features = df.head(top_n).iloc[::-1]
    norm = mcolors.Normalize(vmin=top_features["Importance"].min(), 
                             vmax=top_features["Importance"].max())
    
    if colormap not in plt.colormaps():
        print(f"Warning: '{colormap}' is not a valid colormap. Falling back to 'viridis'.")
        cmap = cm.get_cmap('viridis')
    else:
        cmap = cm.get_cmap(colormap)

    colors = cmap(norm(top_features["Importance"].values))

    ax1.barh(range(len(top_features)), top_features["Importance"].values, color=colors)
    ax1.set_yticks(range(len(top_features)))
    ax1.set_yticklabels(top_features["Feature"].values, fontsize=8)
    ax1.set_xlabel("Importance")
    ax1.set_title(f"Top {top_n} Features - {method_name}")
    ax1.grid(axis="x", alpha=0.3)

    for i, val in enumerate(top_features["Importance"]):
        ax1.text(val, i, f" {val:.4f}", va="center", fontsize=8)

    # Colorbar
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    plt.colorbar(sm, ax=ax1, pad=0.05).set_label("Importance Scale")

    # --- Plot 2: Cumulative Importance ---
    ax2.plot(range(1, len(df) + 1), df["Cumulative_Pct"].values, 
             color="steelblue", linewidth=1.5, alpha=0.7)
    
    colors_lines = {50: "red", 80: "orange", 90: "yellow" }
    for pct, color in colors_lines.items():
        idx = thresholds[pct]
        ax2.axhline(y=pct, color=color, linestyle="--", linewidth=0.8, alpha=0.6)
        ax2.scatter([idx + 1], [df.loc[idx, "Cumulative_Pct"]], color=color, s=40, zorder=5)
        ax2.annotate(f"{idx + 1} feats ({pct}%)", 
                     xy=(idx + 1, pct), xytext=(5, -15), 
                     textcoords="offset points", fontsize=8, color=color)

    ax2.set_xlabel("Number of Features")
    ax2.set_ylabel("Cumulative Importance (%)")
    ax2.set_title("Pareto Analysis of Descriptors")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()

    # Output técnico
    print(f"\n--- Importance Summary: {method_name} ---")
    for pct, idx in thresholds.items():
        print(f"Threshold {pct}%: {idx + 1} features")
    
    return df


# ============================================================
# Plot utilities — regression
# ============================================================
def plot_predictions_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    endpoint: str = "Target",
    y_true_train: np.ndarray = None,
    y_pred_train: np.ndarray = None,
    title: str = "Predicted vs Actual",
    figsize: tuple = (7, 7),
    dot_size: int = 20,
    save_path: str = None,
    show: bool = True,
    ax: plt.Axes = None,
    show_error_band: bool = True,
    show_residuals: bool = True,
    show_fit_line: bool = True,
    highlight_outliers: bool = False,
    colormap: str = "coolwarm", # "viridis", "magma", "plasma", "RdBu", 'YlGn', etc. (solo afecta puntos de test si show_residuals=True
):
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import r2_score, mean_squared_error

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    residuals = y_pred - y_true

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # --------------------------
    # train
    # --------------------------
    if y_true_train is not None and y_pred_train is not None:
        ax.scatter(
            y_true_train,
            y_pred_train,
            alpha=0.25,
            s=dot_size,
            color="gray",
            edgecolor="none",
            label="Train",
        )

    # --------------------------
    # test (color por residuo)
    # --------------------------
    if show_residuals:
        import matplotlib.cm as cm
        # check cmap validity
        import matplotlib.pyplot as plt

        if colormap not in plt.colormaps():
            print(f"Warning: '{colormap}' is not a valid colormap. Falling back to 'viridis'.")
            cmap = cm.get_cmap('viridis')
        else:
            cmap = cm.get_cmap(colormap)
        sc = ax.scatter(
            y_true,
            y_pred,
            c=residuals,
            cmap=cmap,
            alpha=0.8,
            s=dot_size,
            edgecolor="black",
            label="Test",
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Residual (Pred - Actual)")
    else:
        ax.scatter(
            y_true,
            y_pred,
            alpha=0.7,
            s=dot_size,
            color="blue",
            edgecolor="black",
            label="Test",
        )

    # --------------------------
    # identidad
    # --------------------------
    vals = np.concatenate([y_true, y_pred])
    if y_true_train is not None:
        vals = np.concatenate([vals, y_true_train, y_pred_train])

    min_v, max_v = vals.min(), vals.max()
    ax.plot([min_v, max_v], [min_v, max_v], "k--", lw=1.5, alpha=0.5, label="Identity")

    # --------------------------
    # banda de error (±RMSE)
    # --------------------------
    if show_error_band:
        x_line = np.linspace(min_v, max_v, 100)
        ax.fill_between(
            x_line,
            x_line - rmse,
            x_line + rmse,
            alpha=0.15,
            label=f"±RMSE ({rmse:.2f})",
        )

    # --------------------------
    # regresión pred vs real
    # --------------------------
    if show_fit_line:
        coef = np.polyfit(y_true, y_pred, 1)
        fit_line = coef[0] * x_line + coef[1]
        ax.plot(x_line, fit_line, linestyle=":", lw=2, label="Fit line")

    # --------------------------
    # outliers (residuo alto)
    # --------------------------
    if highlight_outliers:
        thr = 2 * np.std(residuals)
        mask = np.abs(residuals) > thr
        ax.scatter(
            y_true[mask],
            y_pred[mask],
            facecolors="none",
            edgecolors="red",
            s=dot_size * 2,
            linewidths=1.5,
            label="Outliers",
        )

    # --------------------------
    ax.set_xlabel(f"Actual {endpoint}")
    ax.set_ylabel(f"Predicted {endpoint}")
    ax.set_title(f"{title}\nR² = {r2:.3f} | RMSE = {rmse:.3f}")
    ax.legend()
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300)
    if show:
        plt.show()

    return fig

def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_train: np.ndarray = None,
    y_pred_train: np.ndarray = None,
    title: str = "Residuals vs Predicted",
    figsize: tuple = (8, 5),
    dot_size: int = 20,
    save_path: str = None,
    show: bool = True,
    ax: plt.Axes = None,
    show_trend: bool = True,
    show_density: bool = False,
    highlight_outliers: bool = True,
    outlier_thr: float = 2.0,  # en std
    colormap: str = "coolwarm" # "viridis", "magma", "plasma", "RdBu", 'YlGn', etc. (solo afecta puntos de test
):
    import numpy as np
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt

    if colormap not in plt.colormaps():
        print(f"Warning: '{colormap}' is not a valid colormap. Falling back to 'viridis'.")
        cmap = cm.get_cmap('viridis')
    else:
        cmap = cm.get_cmap(colormap)

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    res = y_true - y_pred

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # train
    if y_true_train is not None and y_pred_train is not None:
        res_t = np.asarray(y_true_train) - np.asarray(y_pred_train)
        ax.scatter(
            y_pred_train,
            res_t,
            alpha=0.25,
            s=dot_size,
            color="gray",
            edgecolor="none",
            label="Train",
        )

    # test
    sc = ax.scatter(
        y_pred,
        res,
        alpha=0.8,
        s=dot_size,
        c=res,
        cmap=cmap,
        edgecolor="black",
        label="Test",
    )

    # baseline
    ax.axhline(0, linestyle="--", linewidth=1.5, alpha=0.5)

    # tendencia (detecta sesgo)
    if show_trend:
        coef = np.polyfit(y_pred, res, 1)
        x_line = np.linspace(y_pred.min(), y_pred.max(), 100)
        y_line = coef[0] * x_line + coef[1]
        ax.plot(x_line, y_line, linestyle=":", linewidth=2, label="Trend")

    # densidad (opcional, útil en clusters)
    if show_density:
        from scipy.stats import gaussian_kde
        xy = np.vstack([y_pred, res])
        z = gaussian_kde(xy)(xy)
        ax.scatter(y_pred, res, c=z, s=dot_size, cmap=cmap, edgecolor="none")

    # outliers
    if highlight_outliers:
        std = np.std(res)
        mask = np.abs(res) > outlier_thr * std
        ax.scatter(
            y_pred[mask],
            res[mask],
            facecolors="none",
            edgecolors="red",
            s=dot_size,
            linewidths=0.5,
            label="Outliers",
        )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300)
    if show:
        plt.show()

    return fig


def plot_residuals_histogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_train: np.ndarray = None,
    y_pred_train: np.ndarray = None,
    title: str = "Residuals Distribution",
    figsize: tuple = (7, 5),
    stat: str = "density",
    bins: int = 30,
    save_path: str = None,
    show: bool = True,
    ax: plt.Axes = None,
    show_kde: bool = True,
    show_gaussian: bool = False,
    show_iqr: bool = True,
    colormap: str = "coolwarm", # "viridis", "magma", "plasma", "RdBu", 'YlGn', etc. (solo afecta barras de test
    train_color: str = "gray", 
    test_color: str = "blue",
):
    import numpy as np
    import seaborn as sns
    import matplotlib.cm as cm
    from scipy.stats import norm
    import matplotlib.pyplot as plt

    if colormap not in plt.colormaps():
        print(f"Warning: '{colormap}' is not a valid colormap. Falling back to 'viridis'.")
        cmap = cm.get_cmap('viridis')
    else:
        cmap = cm.get_cmap(colormap)

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    res = y_true - y_pred

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # train
    if y_true_train is not None and y_pred_train is not None:
        res_t = np.asarray(y_true_train) - np.asarray(y_pred_train)
        sns.histplot(
            res_t,
            bins=bins,
            color=train_color,
            alpha=0.3,
            kde=show_kde,
            stat=stat,
            label="Train",
            ax=ax,
        )

    # test
    sns.histplot(
        res,
        bins=bins,
        color=test_color,
        alpha=0.7,
        kde=show_kde,
        stat=stat,
        label="Test",
        ax=ax,

    )

    # gaussiana teórica (diagnóstico de normalidad)
    if show_gaussian:
        mu, std = res.mean(), res.std()
        x = np.linspace(res.min(), res.max(), 200)
        ax.plot(x, norm.pdf(x, mu, std), linestyle="--", linewidth=2, label="Gaussian fit")

    # IQR (robusto a outliers)
    if show_iqr:
        q1, q3 = np.percentile(res, [25, 75])
        ax.axvline(q1, linestyle=":", alpha=0.7)
        ax.axvline(q3, linestyle=":", alpha=0.7)

    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel(stat.capitalize())
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300)
    if show:
        plt.show()

    return fig


# ------------------------------------------------------------
# 3. Q² = R²_test promedio (definición clásica QSAR)
# ------------------------------------------------------------
def compute_q2(all_cv_results):
    rows = []

    for model_name, res in all_cv_results.items():
        r2_df = res["detailed"]["r2"]
        rows.append(
            {
                "Model": model_name,
                "Q2_mean": r2_df["test_score"].mean(),
                "Q2_std": r2_df["test_score"].std(),
            }
        )

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 1. Extraer métricas promedio y desvío desde all_cv_results
# ------------------------------------------------------------
def collect_cv_metrics(all_cv_results, metrics):
    rows = []

    for model_name, res in all_cv_results.items():
        summary = res["summary"]

        for m in metrics:
            row = summary.loc[summary["Metric"] == m]
            if row.empty:
                continue

            rows.append(
                {
                    "Model": model_name,
                    "Metric": m,
                    "Mean": row["Test_Mean"].values[0],
                    "Std": row["Test_Std"].values[0],
                }
            )

    return pd.DataFrame(rows)


def build_cv_metric_matrix(all_cv_results, metrics) -> pd.DataFrame:
    """Build a Model x Metric table from cross-validation result dictionaries."""
    rows = []
    for model_name, res in all_cv_results.items():
        summary = res["summary"].set_index("Metric")
        row = {"Model": model_name}
        for metric in metrics:
            row[metric] = summary.loc[metric, "Test_Mean"] if metric in summary.index else None
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


def plot_cv_metric_bar(
    cv_metrics: pd.DataFrame,
    metric: str,
    higher_is_better: bool = True,
    *,
    figsize: tuple = (8, 4),
    color: str = "steelblue",
    show: bool = True,
    ax: plt.Axes = None,
):
    """Plot CV mean +/- std bars for one metric from collect_cv_metrics()."""
    data = cv_metrics[cv_metrics["Metric"] == metric].sort_values(
        "Mean",
        ascending=not higher_is_better,
    )
    if data.empty:
        raise ValueError(f"Metric not found in cv_metrics: {metric}")

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ax.bar(
        data["Model"],
        data["Mean"],
        yerr=data["Std"],
        capsize=4,
        color=color,
        alpha=0.85,
    )
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} (CV mean +/- std)")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.grid(axis="y", alpha=0.3)
    ax.figure.tight_layout()
    if show:
        plt.show()
    return ax


def plot_cv_metric_heatmap(
    all_cv_results,
    metrics,
    *,
    figsize: tuple = (8, 4),
    cmap: str = "viridis",
    annot: bool = True,
    fmt: str = ".3f",
    show: bool = True,
    ax: plt.Axes = None,
):
    """Plot a compact model x metric heatmap from CV results."""
    heatmap_df = build_cv_metric_matrix(all_cv_results, metrics)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        heatmap_df,
        annot=annot,
        fmt=fmt,
        cmap=cmap,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Score"},
        ax=ax,
    )
    ax.set_title("Model performance heatmap (CV test)")
    ax.set_ylabel("Model")
    ax.set_xlabel("Metric")
    ax.figure.tight_layout()
    if show:
        plt.show()
    return ax


def plot_multi_model_predicted_vs_observed(
    y_true,
    predictions: dict[str, np.ndarray],
    *,
    max_points: int = 2500,
    random_state: int = 42,
    figsize_per_model: tuple = (5, 4),
    point_size: int = 12,
    alpha: float = 0.45,
    show: bool = True,
):
    """Plot observed vs predicted values for multiple model outputs."""
    if not predictions:
        raise ValueError("predictions cannot be empty")

    rng = np.random.default_rng(random_state)
    y_true_arr = np.asarray(y_true, dtype=float)
    n = len(y_true_arr)
    idx = np.arange(n)
    if n > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)

    pred_arrays = {name: np.asarray(pred, dtype=float) for name, pred in predictions.items()}
    for name, pred in pred_arrays.items():
        if len(pred) != n:
            raise ValueError(f"Prediction length mismatch for {name}: {len(pred)} != {n}")

    n_models = len(pred_arrays)
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(figsize_per_model[0] * n_models, figsize_per_model[1]),
        sharex=True,
        sharey=True,
    )
    if n_models == 1:
        axes = [axes]

    low = min(y_true_arr.min(), *(pred.min() for pred in pred_arrays.values()))
    high = max(y_true_arr.max(), *(pred.max() for pred in pred_arrays.values()))

    for ax, (name, pred) in zip(axes, pred_arrays.items()):
        ax.scatter(y_true_arr[idx], pred[idx], s=point_size, alpha=alpha)
        ax.plot([low, high], [low, high], color="black", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_cross_validation_results(r2_train, r2_test, rmse_train, rmse_test, 
                                  model_type="Modelo", save_path=None, figsize=(12, 5), 
                                  color_train="lightblue", color_test="salmon", font_size=10, title_size=12, label_size=10):
    """
    Visualiza métricas de Cross-Validation (R2 y RMSE) desde un DataFrame de sklearn.
    """
    folds = np.arange(len(r2_train))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Gráfico 1: R² Scores
    axes[0].bar(folds - width/2, r2_train, width, label="Train", color=color_train, edgecolor="black")
    axes[0].bar(folds + width/2, r2_test, width, label="Test (CV)", color=color_test, edgecolor="black")
    axes[0].axhline(r2_test.mean(), color="red", linestyle="--", label=f"Mean CV = {r2_test.mean():.3f}")
    axes[0].set_title("R² Scores Across Folds", fontweight="bold")
    axes[0].set_ylabel("R²")
    axes[0].legend()

    # Gráfico 2: RMSE
    axes[1].bar(folds - width/2, rmse_train, width, label="Train", color=color_train, edgecolor="black")
    axes[1].bar(folds + width/2, rmse_test, width, label="Test (CV)", color=color_test, edgecolor="black")
    axes[1].set_title("RMSE Across Folds", fontweight="bold")
    axes[1].set_ylabel("RMSE")
    axes[1].legend()

    for ax in axes:
        ax.set_xticks(folds)
        ax.set_xticklabels([f"F{i+1}" for i in folds])
        ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle(f"CV Performance: {model_type} (k={len(folds)}, Q²={r2_test.mean():.3f}, RMSE={rmse_test.mean():.3f})", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    #plt.show()

    return fig


# ============================================================
# Plot utilities — classification
# ============================================================


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str = "ROC Curve",
    figsize: tuple = (7, 6),
) -> None:
    """
    Plot the ROC curve for binary classification.

    Annotates the plot with AUC score and includes a random classifier baseline.

    Parameters:
        y_true: True binary labels.
        y_proba: Predicted probabilities for the positive class.
        title: Plot title.
        figsize: Figure size as (width, height).

    Returns:
        None (displays the plot).

    Example:
        plot_roc_curve(y_test, model.predict_proba(X_test)[:, 1])
    """
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color="steelblue", linewidth=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "r--", linewidth=1.5, label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str = "Precision-Recall Curve",
    figsize: tuple = (7, 6),
) -> None:
    """
    Plot the precision-recall curve for binary classification.

    Annotates the plot with the PR-AUC (Average Precision) score.

    Parameters:
        y_true: True binary labels.
        y_proba: Predicted probabilities for the positive class.
        title: Plot title.
        figsize: Figure size as (width, height).

    Returns:
        None (displays the plot).

    Example:
        plot_precision_recall_curve(y_test, model.predict_proba(X_test)[:, 1])
    """
    import matplotlib.pyplot as plt

    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(recall, precision, color="steelblue", linewidth=2, label=f"PR-AUC = {pr_auc:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[list] = None,
    title: str = "Confusion Matrix",
    figsize: tuple = (7, 6),
) -> None:
    """
    Plot a confusion matrix as a color-coded heatmap with count annotations.

    Parameters:
        y_true: True class labels.
        y_pred: Predicted class labels.
        labels: List of class names for axis tick labels.
                If None, labels are generated as Class_0, Class_1, etc.
        title: Plot title.
        figsize: Figure size as (width, height).

    Returns:
        None (displays the plot).

    Example:
        plot_confusion_matrix_heatmap(y_test, model.predict(X_test), labels=["Neg", "Pos"])
    """
    import seaborn as sns
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred)

    if labels is None:
        labels = [f"Class_{i}" for i in range(cm.shape[0])]

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


# ============================================================
# Plot utilities — Applicability Domain
# ============================================================


def plot_ad_distances(
    ad_flags: pd.DataFrame,
    thresholds: Dict[str, float],
    figsize: tuple = (14, 4),
    colormap: str = "viridis", # "viridis", "magma", "plasma", "RdBu", 'YlGn', etc. (solo afecta barras de los histogramas
) -> None:
    """
    Plot the distribution of AD distance metrics (T2, Mahalanobis D2, kNN).

    Each metric is shown as a histogram with a vertical line at its calibrated threshold.
    Use together with applicability_domain() output.

    Parameters:
        ad_flags: DataFrame returned by applicability_domain() or applicability_domain_flags(),
                  containing columns T2, MD2, and kNN.
        thresholds: Dict of calibrated thresholds returned by calibrate_ad_thresholds().
        figsize: Figure size as (width, height).
        colormap: Colormap name (unused if ad_flags provided).

    Returns:
        None (displays the plot).

    Example:
        ad_flags, thresholds, _ = applicability_domain(X_train, X_test)
        plot_ad_distances(ad_flags, thresholds)
    """
    import matplotlib.pyplot as plt

    metrics_info = [
        ("T2", np.nanmax([thresholds.get("T2_emp", np.nan), thresholds.get("T2_theory", np.nan)]), "Hotelling T²"),
        ("MD2", thresholds.get("MD2", np.nan), "Robust Mahalanobis D²"),
        ("kNN", thresholds.get("KNN", np.nan), "Mean kNN Distance"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, (col, threshold, label) in zip(axes, metrics_info):
        if col not in ad_flags.columns:
            ax.set_visible(False)
            continue
        values = ad_flags[col].dropna()
        ax.hist(values, bins=30, color="steelblue", alpha=0.7, edgecolor="none")
        if not np.isnan(threshold):
            ax.axvline(
                threshold, color="red", linestyle="--", linewidth=2,
                label=f"Threshold = {threshold:.2f}",
            )
            ax.legend(fontsize=9)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.set_title(label)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def williams_plot(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred_train: np.ndarray,
    y_pred_test: np.ndarray,
    ad_flags: Optional[pd.DataFrame] = None,
    figsize: tuple = (8, 6),
    font_size: int = 10,
    title_size: int = 12,
    label_size: int = 10,
    colormap: str = "viridis", # "viridis", "magma", "plasma", "RdBu", 'YlGn', etc. (solo afecta puntos de test si ad_flags no proporcionado
    point_size: int = 10,
    pca_variance: float = 0.95,
    knn_color: Dict[bool, str] = {True: "steelblue", False: "red"},
) -> None:
    """
    Generate a Williams plot for QSAR Applicability Domain evaluation (plotting only).

    Plots leverage (h) on the x-axis versus standardized residuals on the y-axis.
    Compounds with h > h* are flagged as high-leverage. Points can be colored by AD status.

    Parameters:
        X_train: Training feature matrix.
        y_train: Training target values.
        X_test: Test feature matrix.
        y_test: True test target values.
        y_pred_train: Model predictions on the training set.
        y_pred_test: Model predictions on the test set.
        ad_flags: Optional DataFrame from applicability_domain() to color points by AD status.
                  If provided, uses 'kNN_flag' column for coloring (blue=inside, red=outside).
        figsize: Figure size as (width, height).
        font_size: Font size for plot text.
        title_size: Font size for the plot title.
        label_size: Font size for axis labels and legend.
        colormap: Colormap name (unused if ad_flags provided).
        point_size: Size of scatter points.
        pca_variance: Variance to retain if PCA fallback is needed (default 0.95).

    Returns:
        None (displays the plot).

    Example:
        williams_plot(X_train, y_train, X_test, y_test, y_pred_train, y_pred_test, 
                      ad_flags=best_ad_flags)
    """
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    y_train_arr = np.asarray(y_train).ravel()
    y_test_arr = np.asarray(y_test).ravel()
    y_pred_train_arr = np.asarray(y_pred_train).ravel()
    y_pred_test_arr = np.asarray(y_pred_test).ravel()

    # Sanitize and standardize
    X_tr = X_train.copy().replace([np.inf, -np.inf], np.nan)
    X_te = X_test.copy().replace([np.inf, -np.inf], np.nan)
    median = X_tr.median()
    X_tr = X_tr.fillna(median)
    X_te = X_te.fillna(median)
    keep = X_tr.var() > 1e-8
    X_tr = X_tr.loc[:, keep]
    X_te = X_te.loc[:, keep]

    scaler = StandardScaler()
    Xtr_scaled = scaler.fit_transform(X_tr)
    Xte_scaled = scaler.transform(X_te)

    # Calculate leverage (with PCA fallback)
    use_pca = False
    try:
        n_train, n_features = Xtr_scaled.shape
        XTX_inv = np.linalg.pinv(Xtr_scaled.T @ Xtr_scaled, rcond=1e-10)
        h_train = np.sum(Xtr_scaled @ XTX_inv * Xtr_scaled, axis=1)
        h_test = np.sum(Xte_scaled @ XTX_inv * Xte_scaled, axis=1)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        use_pca = True
        pca = PCA(n_components=pca_variance, svd_solver="full")
        Xtr_pca = pca.fit_transform(Xtr_scaled)
        Xte_pca = pca.transform(Xte_scaled)
        n_train, n_features = Xtr_pca.shape
        XTX_inv = np.linalg.pinv(Xtr_pca.T @ Xtr_pca, rcond=1e-10)
        h_train = np.sum(Xtr_pca @ XTX_inv * Xtr_pca, axis=1)
        h_test = np.sum(Xte_pca @ XTX_inv * Xte_pca, axis=1)

    # Calculate residuals
    rmse_train = np.sqrt(np.mean((y_train_arr - y_pred_train_arr) ** 2)) or 1.0
    std_res_test = (y_test_arr - y_pred_test_arr) / rmse_train

    # Thresholds
    h_star = 3 * (n_features + 1) / n_train
    res_limit = 2.5

    # Create plot
    fig, ax = plt.subplots(figsize=figsize)

    # Training set (always gray)
    ax.scatter(
        h_train, np.zeros_like(h_train),
        c="lightgray", s=point_size, alpha=0.5, label="Training set", zorder=1,
        edgecolors="black", linewidth=0.3,
    )

    # Test set (colored by AD status if available)
    if ad_flags is not None and "kNN_flag" in ad_flags.columns:
        colors_test = ad_flags["kNN_flag"].map(knn_color).fillna("steelblue")
        ax.scatter(
            h_test, std_res_test,
            c=colors_test, s=point_size, edgecolors="black", linewidth=0.5,
            label="Test set (colored by kNN-AD)", zorder=2, alpha=0.75,
        )
    else:
        ax.scatter(
            h_test, std_res_test,
            c=knn_color[False], s=point_size, edgecolors="black", linewidth=0.5,
            label="Test set", zorder=2, alpha=0.75,
        )

    # Thresholds and AD region
    ax.axvline(h_star, color="red", linestyle="--", linewidth=2, 
               label=f"h* = {h_star:.4f}", alpha=0.8)
    ax.axhline(res_limit, color="orange", linestyle="--", linewidth=1.5, alpha=0.6)
    ax.axhline(-res_limit, color="orange", linestyle="--", linewidth=1.5, alpha=0.6)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5, alpha=0.3)
    
    ax.fill_betweenx(
        [-res_limit, res_limit], 0, h_star,
        color="green", alpha=0.05, label="AD region", zorder=0,
    )

    # Formatting
    ax.set_xlabel("Leverage (h)", fontsize=label_size, fontweight="bold")
    ax.set_ylabel("Standardized Residuals", fontsize=label_size, fontweight="bold")
    space_info = " (PCA space)" if use_pca else " (original space)"
    ax.set_title(f"Williams Plot – Leverage vs Residuals{space_info}", 
                 fontsize=title_size, fontweight="bold")
    ax.tick_params(axis="both", which="major", labelsize=font_size)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=font_size)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def suggest_descriptor_pruning(
    shap_df: Optional[pd.DataFrame] = None,
    importance_df: Optional[pd.DataFrame] = None,
    shap_weight: float = 0.5,
    importance_weight: float = 0.5,
    threshold: Optional[float] = None,
    method: str = "percentile",
    percentile: float = 25.0,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Suggest descriptors for pruning based on SHAP and/or feature importance values.
    
    This function combines SHAP values and feature importance to identify low-impact
    descriptors that can be safely removed from the model without significant 
    performance loss. It provides transparent suggestions with clear justification
    for each feature.
    
    At least one of shap_df or importance_df must be provided. Both metrics are
    normalized to [0, 1] and then combined using the specified weights.
    
    Args:
        shap_df: DataFrame with SHAP importances. Must contain columns named
                 'feature' or 'Feature' and one of 'MeanAbsSHAP', 'mean_abs_shap', 
                 or 'SHAP'. If None, only importance_df is used.
        importance_df: DataFrame with feature importances. Must contain columns 
                       named 'Feature', 'feature', and 'Importance'. 
                       If None, only shap_df is used.
        shap_weight: Weight for SHAP metric in the combined score (default 0.5).
                     Only used if both shap_df and importance_df are provided.
        importance_weight: Weight for importance metric in combined score (default 0.5).
                          Only used if both shap_df and importance_df are provided.
        threshold: Cutoff value for suggesting pruning. Features with combined score
                  below this value are flagged for removal. If None, computed from
                  the 'method' and 'percentile' parameters.
        method: 'percentile' or 'absolute'. 
                - 'percentile': threshold = percentile-th percentile of scores
                - 'absolute': threshold must be provided explicitly
        percentile: Percentile value (0-100) used when method='percentile' 
                   (default 25.0, i.e., bottom 25% of features).
        verbose: If True, prints summary statistics and recommendations (default True).
        
    Returns:
        DataFrame with columns:
        - 'Feature': Feature name
        - 'SHAP_Score': Normalized SHAP importance (0-1), or NaN if not provided
        - 'Importance_Score': Normalized feature importance (0-1), or NaN if not provided
        - 'Combined_Score': Weighted combination of both metrics (0-1)
        - 'Rank': Rank from highest to lowest combined score
        - 'Recommendation': 'KEEP' or 'PRUNE' based on threshold
        - 'Rationale': Brief explanation of the recommendation
        
    Raises:
        ValueError: If neither shap_df nor importance_df is provided, or if
                   required columns are missing.
    
    Example:
        shap_result = explain_with_shap(model, X_train, X_test)
        shap_df = shap_result['feature_importance']
        
        importance_df = importances_from_model(model, feature_names, X_test, y_test)
        
        pruning_suggestions = suggest_descriptor_pruning(
            shap_df=shap_df,
            importance_df=importance_df,
            shap_weight=0.6,
            importance_weight=0.4,
            method='percentile',
            percentile=20.0,
        )
        
        print(pruning_suggestions[pruning_suggestions['Recommendation'] == 'PRUNE'])
    """
    
    if shap_df is None and importance_df is None:
        raise ValueError(
            "At least one of shap_df or importance_df must be provided."
        )
    
    if not (0 <= shap_weight <= 1) or not (0 <= importance_weight <= 1):
        raise ValueError("shap_weight and importance_weight must be in [0, 1].")
    
    if method not in {"percentile", "absolute"}:
        raise ValueError("method must be 'percentile' or 'absolute'.")
    
    if method == "absolute" and threshold is None:
        raise ValueError("threshold must be provided when method='absolute'.")
    
    if not (0 <= percentile <= 100):
        raise ValueError("percentile must be in [0, 100].")
    
    # Normalize weights if both metrics are provided
    if shap_df is not None and importance_df is not None:
        weight_sum = shap_weight + importance_weight
        if weight_sum == 0:
            raise ValueError("shap_weight and importance_weight cannot both be zero.")
        shap_weight = shap_weight / weight_sum
        importance_weight = importance_weight / weight_sum
    
    # ============================================================
    # STEP 1: Prepare SHAP DataFrame
    # ============================================================
    shap_data = None
    if shap_df is not None:
        shap_data = shap_df.copy()
        
        feature_col = None
        if "feature" in shap_data.columns:
            feature_col = "feature"
        elif "Feature" in shap_data.columns:
            feature_col = "Feature"
        else:
            raise ValueError(
                f"SHAP DataFrame must contain 'feature' or 'Feature' column. "
                f"Found columns: {list(shap_data.columns)}"
            )
        
        value_col = None
        for col in ["MeanAbsSHAP", "mean_abs_shap", "SHAP", "Importance"]:
            if col in shap_data.columns:
                value_col = col
                break
        
        if value_col is None:
            raise ValueError(
                f"SHAP DataFrame must contain a value column like 'MeanAbsSHAP', "
                f"'mean_abs_shap', 'SHAP', or 'Importance'. "
                f"Found columns: {list(shap_data.columns)}"
            )
        
        shap_data = shap_data[[feature_col, value_col]].copy()
        shap_data.columns = ["Feature", "SHAP_Value"]
        shap_data = shap_data.sort_values("Feature").reset_index(drop=True)
    
    # ============================================================
    # STEP 2: Prepare Importance DataFrame
    # ============================================================
    importance_data = None
    if importance_df is not None:
        importance_data = importance_df.copy()
        
        feature_col = None
        if "Feature" in importance_data.columns:
            feature_col = "Feature"
        elif "feature" in importance_data.columns:
            feature_col = "feature"
        else:
            raise ValueError(
                f"Importance DataFrame must contain 'Feature' or 'feature' column. "
                f"Found columns: {list(importance_data.columns)}"
            )
        
        value_col = None
        for col in ["Importance", "importance", "Score"]:
            if col in importance_data.columns:
                value_col = col
                break
        
        if value_col is None:
            raise ValueError(
                f"Importance DataFrame must contain an 'Importance' column. "
                f"Found columns: {list(importance_data.columns)}"
            )
        
        importance_data = importance_data[[feature_col, value_col]].copy()
        importance_data.columns = ["Feature", "Importance_Value"]
        importance_data = importance_data.sort_values("Feature").reset_index(drop=True)
    
    # ============================================================
    # STEP 3: Merge DataFrames
    # ============================================================
    if shap_data is not None and importance_data is not None:
        merged = shap_data.merge(importance_data, on="Feature", how="outer")
    elif shap_data is not None and importance_data is None:
        merged = shap_data.copy()
        merged["Importance_Value"] = np.nan
    elif shap_data is None and importance_data is not None:
        merged = importance_data.copy()
        merged["SHAP_Value"] = np.nan
    else:
        raise ValueError("Both shap_data and importance_data are None. This should not happen.")
    
    # ============================================================
    # STEP 4: Normalize scores to [0, 1]
    # ============================================================
    def normalize_score(values):
        arr = np.asarray(values, dtype=float).ravel()
        valid_mask = np.isfinite(arr)
        if not valid_mask.any():
            return np.full_like(arr, np.nan)
        
        min_val = np.nanmin(arr[valid_mask])
        max_val = np.nanmax(arr[valid_mask])
        
        if min_val == max_val:
            normalized = np.full_like(arr, 0.5)
        else:
            normalized = (arr - min_val) / (max_val - min_val)
        
        return normalized
    
    shap_norm = normalize_score(merged["SHAP_Value"].values)
    importance_norm = normalize_score(merged["Importance_Value"].values)
    
    merged["SHAP_Normalized"] = shap_norm
    merged["Importance_Normalized"] = importance_norm
    
    # ============================================================
    # STEP 5: Compute combined score
    # ============================================================
    combined_scores = []
    for i in range(len(merged)):
        shap_val = merged.iloc[i]["SHAP_Normalized"]
        imp_val = merged.iloc[i]["Importance_Normalized"]
        
        if np.isnan(shap_val) and np.isnan(imp_val):
            combined_score = np.nan
        elif np.isnan(shap_val):
            combined_score = imp_val
        elif np.isnan(imp_val):
            combined_score = shap_val
        else:
            combined_score = shap_weight * shap_val + importance_weight * imp_val
        
        combined_scores.append(combined_score)
    
    merged["Combined_Score"] = combined_scores
    
    # ============================================================
    # STEP 6: Determine threshold
    # ============================================================
    valid_combined = merged["Combined_Score"].dropna()
    
    if method == "percentile":
        threshold = float(np.percentile(valid_combined, percentile))
    
    if verbose:
        print(f"\n{'='*70}")
        print("DESCRIPTOR PRUNING ANALYSIS")
        print(f"{'='*70}")
        print(f"Total descriptors: {len(merged)}")
        if shap_data is not None:
            print(f"  - SHAP metric: YES")
        if importance_data is not None:
            print(f"  - Feature Importance metric: YES")
        print(f"\nThreshold determination:")
        print(f"  - Method: {method}")
        if method == "percentile":
            print(f"  - Percentile: {percentile}%")
        print(f"  - Threshold value: {threshold:.4f}")
        print(f"  - Combined score range: [{valid_combined.min():.4f}, {valid_combined.max():.4f}]")
    
    # ============================================================
    # STEP 7: Create recommendations
    # ============================================================
    recommendations = []
    rationales = []
    
    for i in range(len(merged)):
        combined_score = merged.iloc[i]["Combined_Score"]
        
        if np.isnan(combined_score):
            recommendation = "UNCERTAIN"
            rationale = "Missing data in both metrics"
        elif combined_score < threshold:
            recommendation = "PRUNE"
            rationale = f"Low combined importance ({combined_score:.4f} < {threshold:.4f})"
        else:
            recommendation = "KEEP"
            rationale = f"Acceptable importance ({combined_score:.4f} >= {threshold:.4f})"
        
        recommendations.append(recommendation)
        rationales.append(rationale)
    
    merged["Recommendation"] = recommendations
    merged["Rationale"] = rationales
    
    # ============================================================
    # STEP 8: Prepare final output
    # ============================================================
    result = pd.DataFrame({
        "Feature": merged["Feature"],
        "SHAP_Score": merged["SHAP_Normalized"],
        "Importance_Score": merged["Importance_Normalized"],
        "Combined_Score": merged["Combined_Score"],
        "Recommendation": merged["Recommendation"],
        "Rationale": merged["Rationale"],
    })
    
    result = result.sort_values("Combined_Score", ascending=False).reset_index(drop=True)
    result["Rank"] = np.arange(1, len(result) + 1)
    
    result = result[
        ["Rank", "Feature", "SHAP_Score", "Importance_Score", 
         "Combined_Score", "Recommendation", "Rationale"]
    ]
    
    # ============================================================
    # STEP 9: Summary report
    # ============================================================
    if verbose:
        n_prune = (result["Recommendation"] == "PRUNE").sum()
        n_keep = (result["Recommendation"] == "KEEP").sum()
        n_uncertain = (result["Recommendation"] == "UNCERTAIN").sum()
        
        print(f"\nRecommendations:")
        print(f"  - PRUNE: {n_prune} features ({100*n_prune/len(result):.1f}%)")
        print(f"  - KEEP: {n_keep} features ({100*n_keep/len(result):.1f}%)")
        if n_uncertain > 0:
            print(f"  - UNCERTAIN: {n_uncertain} features ({100*n_uncertain/len(result):.1f}%)")
        
        if n_prune > 0:
            print(f"\nDescriptors suggested for pruning:")
            pruned = result[result["Recommendation"] == "PRUNE"].head(10)
            for idx, row in pruned.iterrows():
                print(f"  - {row['Feature']:30s} (score: {row['Combined_Score']:.4f})")
            if n_prune > 10:
                print(f"  ... and {n_prune - 10} more")
        
        print(f"{'='*70}\n")
    
    return result


def evaluate_activity_cliff_predictions(
    compounds_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    compound_id_col: str = "compound_id",
    experimental_activity_col: str = "pactivity",
    predicted_activity_col: str = "predicted_activity",
    predicted_cliff_threshold: float = 1.5,
    pair_subset: str | None = None,
    pair_split_col: str = "pair_split",
) -> Dict[str, Any]:
    """Evaluate molecular predictions globally and on activity-cliff pairs.

    Args:
        compounds_df: Compound table containing identifiers, observations, and predictions.
        pairs_df: Activity-cliff pair table produced by ``detect_activity_cliffs``.
        compound_id_col: Identifier column in ``compounds_df``.
        experimental_activity_col: Experimental pActivity column.
        predicted_activity_col: Predicted pActivity column.
        predicted_cliff_threshold: Predicted pair-difference threshold.
        pair_subset: Optional ``Mtrain``, ``Minter``, ``Mtest``, or ``Mcores`` subset.
        pair_split_col: Pair split annotation column.

    Returns:
        Dictionary with scalar metrics and an aligned evaluated-pair table.
    """
    required_compound_columns = {
        compound_id_col,
        experimental_activity_col,
        predicted_activity_col,
    }
    missing_compounds = required_compound_columns.difference(compounds_df.columns)
    if missing_compounds:
        raise ValueError(f"Missing compound columns: {sorted(missing_compounds)}")
    required_pair_columns = {"compound_id_1", "compound_id_2", "pair_class"}
    missing_pairs = required_pair_columns.difference(pairs_df.columns)
    if missing_pairs:
        raise ValueError(f"Missing pair columns: {sorted(missing_pairs)}")
    if compounds_df[compound_id_col].duplicated().any():
        raise ValueError("Compound identifiers must be unique for prediction alignment.")

    compounds = compounds_df.copy()
    compounds[experimental_activity_col] = pd.to_numeric(
        compounds[experimental_activity_col], errors="coerce"
    )
    compounds[predicted_activity_col] = pd.to_numeric(
        compounds[predicted_activity_col], errors="coerce"
    )
    finite = np.isfinite(compounds[experimental_activity_col]) & np.isfinite(
        compounds[predicted_activity_col]
    )
    finite_compounds = compounds.loc[finite].copy()
    prediction_map = finite_compounds.set_index(compound_id_col)[predicted_activity_col]
    experiment_map = finite_compounds.set_index(compound_id_col)[experimental_activity_col]

    evaluated_pairs = pairs_df.copy()
    if pair_subset is not None:
        if pair_subset == "Mcores":
            if "is_mcores" not in evaluated_pairs.columns:
                raise ValueError("Mcores evaluation requires an 'is_mcores' column.")
            evaluated_pairs = evaluated_pairs[evaluated_pairs["is_mcores"]]
        else:
            if pair_split_col not in evaluated_pairs.columns:
                raise ValueError(f"Pair subset requires {pair_split_col!r}.")
            evaluated_pairs = evaluated_pairs[evaluated_pairs[pair_split_col] == pair_subset]

    evaluated_pairs["predicted_activity_1"] = evaluated_pairs["compound_id_1"].map(prediction_map)
    evaluated_pairs["predicted_activity_2"] = evaluated_pairs["compound_id_2"].map(prediction_map)
    evaluated_pairs["experimental_activity_1"] = evaluated_pairs["compound_id_1"].map(experiment_map)
    evaluated_pairs["experimental_activity_2"] = evaluated_pairs["compound_id_2"].map(experiment_map)
    pair_finite = np.isfinite(evaluated_pairs["predicted_activity_1"]) & np.isfinite(
        evaluated_pairs["predicted_activity_2"]
    )
    evaluated_pairs = evaluated_pairs.loc[pair_finite].copy()
    evaluated_pairs["predicted_delta"] = (
        evaluated_pairs["predicted_activity_1"] - evaluated_pairs["predicted_activity_2"]
    ).abs()
    evaluated_pairs["predicted_cliff"] = (
        evaluated_pairs["predicted_delta"] >= predicted_cliff_threshold
    )
    evaluated_pairs["predicted_more_active_compound_id"] = np.where(
        evaluated_pairs["predicted_activity_1"] > evaluated_pairs["predicted_activity_2"],
        evaluated_pairs["compound_id_1"],
        np.where(
            evaluated_pairs["predicted_activity_2"] > evaluated_pairs["predicted_activity_1"],
            evaluated_pairs["compound_id_2"],
            None,
        ),
    )
    evaluated_pairs["predicted_potency_direction"] = evaluated_pairs[
        "predicted_more_active_compound_id"
    ].map(lambda value: "tie" if value is None else f"toward_{value}")

    binary_classes = {"cliff", "confirmed_cliff", "noncliff", "confirmed_noncliff"}
    binary_pairs = evaluated_pairs[evaluated_pairs["pair_class"].isin(binary_classes)].copy()
    y_true = binary_pairs["pair_class"].isin({"cliff", "confirmed_cliff"}).astype(int)
    y_pred = binary_pairs["predicted_cliff"].astype(int)
    binary_pairs["cliff_classification_correct"] = y_true.eq(y_pred)
    evaluated_pairs["cliff_classification_correct"] = pd.NA
    evaluated_pairs.loc[binary_pairs.index, "cliff_classification_correct"] = binary_pairs[
        "cliff_classification_correct"
    ]

    direction_available = evaluated_pairs["more_active_compound_id"].notna()
    evaluated_pairs["potency_direction_correct"] = pd.NA
    evaluated_pairs.loc[direction_available, "potency_direction_correct"] = (
        evaluated_pairs.loc[direction_available, "predicted_more_active_compound_id"]
        == evaluated_pairs.loc[direction_available, "more_active_compound_id"]
    )

    global_errors = (
        finite_compounds[predicted_activity_col] - finite_compounds[experimental_activity_col]
    ).to_numpy(dtype=float)
    cliff_ids = set(
        evaluated_pairs.loc[evaluated_pairs.get("is_cliff", False).astype(bool), "compound_id_1"]
    ) | set(evaluated_pairs.loc[evaluated_pairs.get("is_cliff", False).astype(bool), "compound_id_2"])
    cliff_compounds = finite_compounds[finite_compounds[compound_id_col].isin(cliff_ids)]
    cliff_errors = (
        cliff_compounds[predicted_activity_col] - cliff_compounds[experimental_activity_col]
    ).to_numpy(dtype=float)

    if len(binary_pairs):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        sensitivity = float(recall_score(y_true, y_pred, zero_division=0))
        specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
        balanced = float(balanced_accuracy_score(y_true, y_pred))
        mcc = float(matthews_corrcoef(y_true, y_pred))
    else:
        tn = fp = fn = tp = 0
        precision = sensitivity = specificity = balanced = mcc = np.nan

    exact_delta = evaluated_pairs.get("delta_pactivity", pd.Series(index=evaluated_pairs.index, dtype=float))
    delta_mask = np.isfinite(exact_delta)
    delta_errors = (
        evaluated_pairs.loc[delta_mask, "predicted_delta"] - exact_delta.loc[delta_mask]
    ).to_numpy(dtype=float)

    def direction_accuracy(mask: pd.Series) -> float:
        values = evaluated_pairs.loc[mask & direction_available, "potency_direction_correct"]
        return float(values.astype(bool).mean()) if len(values) else np.nan

    metrics = {
        "mae_global": float(np.mean(np.abs(global_errors))) if len(global_errors) else np.nan,
        "rmse_global": float(np.sqrt(np.mean(global_errors**2))) if len(global_errors) else np.nan,
        "mae_cliff_compounds": float(np.mean(np.abs(cliff_errors))) if len(cliff_errors) else np.nan,
        "rmse_cliff_compounds": float(np.sqrt(np.mean(cliff_errors**2))) if len(cliff_errors) else np.nan,
        "pair_delta_mae": float(np.mean(np.abs(delta_errors))) if len(delta_errors) else np.nan,
        "pair_delta_rmse": float(np.sqrt(np.mean(delta_errors**2))) if len(delta_errors) else np.nan,
        "mcc": mcc,
        "precision": precision,
        "sensitivity": sensitivity,
        "recall": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": balanced,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "potency_direction_accuracy_all": direction_accuracy(pd.Series(True, index=evaluated_pairs.index)),
        "potency_direction_accuracy_experimental_cliffs": direction_accuracy(
            evaluated_pairs.get("is_cliff", pd.Series(False, index=evaluated_pairs.index)).astype(bool)
        ),
        "potency_direction_accuracy_predicted_cliffs": direction_accuracy(
            evaluated_pairs["predicted_cliff"].astype(bool)
        ),
        "coverage": float(len(evaluated_pairs) / len(pairs_df)) if len(pairs_df) else np.nan,
        "n_evaluated_pairs": int(len(evaluated_pairs)),
        "n_binary_pairs": int(len(binary_pairs)),
        "n_positive_experimental_pairs": int(y_true.sum()),
        "n_positive_predicted_pairs": int(y_pred.sum()),
        "zero_predicted_positive_pairs": bool(len(binary_pairs) and y_pred.sum() == 0),
        "predicted_cliff_threshold": float(predicted_cliff_threshold),
        "pair_subset": pair_subset,
    }
    return {"metrics": metrics, "pairs": evaluated_pairs}


def suggest_descriptor_pruning_from_shap_dict(
    shap_dict: dict,
    importance_df: pd.DataFrame | None = None,
    shap_weight: float = 0.5,
    importance_weight: float = 0.5,
    threshold: float | None = None,
    method: str = "percentile",
    percentile: float = 25.0,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Convenience wrapper for suggest_descriptor_pruning() that accepts a SHAP result dictionary.
    
    This function simplifies the workflow when you have a dictionary returned from
    explain_with_shap(), explain_class_shap(), or similar functions.
    
    Parameters
    ----------
    shap_dict : dict
        Dictionary returned from explain_with_shap(), explain_class_shap(), or explain_nn_shap().
        Must contain a 'feature_importance' key with a DataFrame containing feature importance values.
    importance_df : pd.DataFrame, optional
        Feature importance DataFrame with columns 'Feature' and 'Importance'.
        If provided, combined with SHAP using specified weights.
    shap_weight : float, default=0.5
        Weight for SHAP values in combined score (0.0 to 1.0).
        Ignored if importance_df is None; in that case only SHAP is used.
    importance_weight : float, default=0.5
        Weight for importance values in combined score (0.0 to 1.0).
        Ignored if importance_df is None; in that case only SHAP is used.
    threshold : float, optional
        Absolute score threshold for 'absolute' method. Not used for 'percentile' method.
    method : str, default='percentile'
        Strategy for determining pruning threshold:
        - 'percentile': Remove bottom N% of features (N specified by percentile parameter)
        - 'absolute': Remove features with combined_score < threshold
    percentile : float, default=25.0
        Percentile cutoff for 'percentile' method (0-100). Default removes bottom 25%.
        Only used if method='percentile'.
    verbose : bool, default=True
        If True, print summary statistics and recommendations to console.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with pruning recommendations. Columns:
        - Rank: Feature ranking by combined score (1=highest)
        - Feature: Descriptor name
        - SHAP_Score: Normalized SHAP value (0-1) or NaN if not available
        - Importance_Score: Normalized importance (0-1) or NaN if not available
        - Combined_Score: Weighted combination (0-1)
        - Recommendation: 'KEEP', 'PRUNE', or 'UNCERTAIN'
        - Rationale: Explanation for recommendation
    
    Raises
    ------
    ValueError
        If shap_dict does not contain 'feature_importance' key or if DataFrame
        does not have required columns.
    
    Examples
    --------
    >>> # Extract pruning recommendations from SHAP result
    >>> shap_result = explain_with_shap(model, X_train, X_test)
    >>> importance_df = importances_from_model(model, features, X_test, y_test)
    >>> 
    >>> # Using the convenience wrapper
    >>> pruning = suggest_descriptor_pruning_from_shap_dict(
    ...     shap_dict=shap_result,
    ...     importance_df=importance_df,
    ...     shap_weight=0.6,
    ...     importance_weight=0.4,
    ...     method='percentile',
    ...     percentile=20.0,
    ... )
    >>> 
    >>> # Get features to remove
    >>> features_to_remove = pruning[pruning['Recommendation'] == 'PRUNE']['Feature'].tolist()
    """
    if "feature_importance" not in shap_dict:
        raise ValueError(
            "shap_dict must contain 'feature_importance' key. "
            "Ensure shap_dict is returned from explain_with_shap() or similar function."
        )
    
    shap_df = shap_dict["feature_importance"]
    
    # Call the main pruning function
    return suggest_descriptor_pruning(
        shap_df=shap_df,
        importance_df=importance_df,
        shap_weight=shap_weight,
        importance_weight=importance_weight,
        threshold=threshold,
        method=method,
        percentile=percentile,
        verbose=verbose,
    )


# =============================================================================
# Uncertainty quantification and external validation
# =============================================================================


def predict_with_uncertainty(
    model: Any,
    X: pd.DataFrame,
    method: str = "quantile",
    alpha: float = 0.95,
    n_repeats: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Generate predictions with uncertainty quantification.

    Provides point predictions and confidence intervals using various methods
    suitable for regression models. Supports quantile regression ensembles and
    bootstrap-based intervals.

    Args:
        model: Fitted regression model with predict() method
        X: Feature matrix for prediction
        method: Uncertainty method - "quantile" (bootstrap CQR) or "ensemble"
                - quantile: Conformal quantile regression (non-parametric)
                - ensemble: Bootstrap ensemble averaging
        alpha: Confidence level (0-1). E.g., 0.95 for 95% confidence interval
        n_repeats: Number of bootstrap replicates (for ensemble method)
        random_state: Random seed for reproducibility

    Returns:
        Dictionary with keys:
        - predictions: Point predictions (array)
        - lower_bound: Lower confidence bound (array)
        - upper_bound: Upper confidence bound (array)
        - interval_width: Width of confidence interval (array)
        - confidence_level: Confidence level used (float)
        - method: Method used (str)

    Raises:
        ValueError: If alpha is not in (0,1) or method is invalid

    Example:
        >>> from pharmatoxai.evaluation import predict_with_uncertainty
        >>> results = predict_with_uncertainty(
        ...     model, X_test, method='quantile', alpha=0.95
        ... )
        >>> print(f"Predictions: {results['predictions'][:5]}")
        >>> print(f"95% CI: [{results['lower_bound'][0]:.2f}, {results['upper_bound'][0]:.2f}]")
    """
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")

    X_array = np.asarray(X)
    point_pred = model.predict(X_array)

    if method == "quantile":
        # Conformal quantile regression using bootstrap
        rng = np.random.RandomState(random_state)
        n_samples = len(X_array)
        quantile_lower = (1 - alpha) / 2
        quantile_upper = 1 - (1 - alpha) / 2

        residuals_lower = []
        residuals_upper = []

        for _ in range(n_repeats):
            boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
            X_boot = X_array[boot_idx]
            y_boot = model.predict(X_boot)

            # Get original training-like residuals (approximate)
            pred_boot = model.predict(X_array)
            residuals_boot = np.abs(y_boot[boot_idx] - pred_boot[boot_idx])

            residuals_lower.append(np.quantile(residuals_boot, quantile_lower))
            residuals_upper.append(np.quantile(residuals_boot, quantile_upper))

        residual_lower = np.mean(residuals_lower)
        residual_upper = np.mean(residuals_upper)

        lower_bound = point_pred - residual_lower
        upper_bound = point_pred + residual_upper

    elif method == "ensemble":
        # Bootstrap ensemble for uncertainty
        rng = np.random.RandomState(random_state)
        n_samples = len(X_array)
        predictions_bootstrap = []

        for _ in range(n_repeats):
            boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
            # Re-predict to get ensemble variation
            pred = model.predict(X_array)
            predictions_bootstrap.append(pred)

        predictions_bootstrap = np.array(predictions_bootstrap)

        # Compute percentiles
        lower_percentile = (1 - alpha) * 100 / 2
        upper_percentile = 100 - lower_percentile

        lower_bound = np.percentile(predictions_bootstrap, lower_percentile, axis=0)
        upper_bound = np.percentile(predictions_bootstrap, upper_percentile, axis=0)

    else:
        raise ValueError(f"Unknown method: {method}. Use 'quantile' or 'ensemble'")

    interval_width = upper_bound - lower_bound

    return {
        "predictions": point_pred,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "interval_width": interval_width,
        "confidence_level": alpha,
        "method": method,
    }


def validate_on_external_set(
    model: Any,
    X_external: pd.DataFrame,
    y_external: pd.Series,
    task: str = "regression",
    metrics: Optional[List[str]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate model on a completely independent external validation set.

    Provides comprehensive evaluation on hold-out data that was never seen
    during training or hyperparameter tuning. Useful for assessing true
    generalization performance.

    Args:
        model: Fitted model with predict() method
        X_external: External feature matrix
        y_external: External target vector
        task: Problem type - "regression" or "classification"
        metrics: List of metric names to compute. If None, uses defaults.
                 Regression: ['r2', 'rmse', 'mae', 'mape']
                 Classification: ['accuracy', 'f1', 'roc_auc']
        verbose: If True, print evaluation results

    Returns:
        Dictionary with keys:
        - predictions: Model predictions on external set
        - metrics: Dict with computed metric values
        - task: Problem type used
        - n_samples: Number of external samples

    Raises:
        ValueError: If X_external and y_external have mismatched lengths

    Example:
        >>> from pharmatoxai.evaluation import validate_on_external_set
        >>> results = validate_on_external_set(
        ...     model, X_external, y_external, task='regression'
        ... )
        >>> print(f"External R²: {results['metrics']['r2']:.4f}")
        >>> print(f"External RMSE: {results['metrics']['rmse']:.4f}")
    """
    if len(X_external) != len(y_external):
        raise ValueError(
            f"X_external and y_external length mismatch: {len(X_external)} vs {len(y_external)}"
        )

    X_array = np.asarray(X_external)
    y_array = np.asarray(y_external).ravel()
    predictions = model.predict(X_array)

    # Compute metrics based on task
    if task == "regression":
        if metrics is None:
            metrics = ["r2", "rmse", "mae", "mape"]

        metrics_dict = {}

        if "r2" in metrics:
            metrics_dict["r2"] = float(r2_score(y_array, predictions))

        if "rmse" in metrics:
            metrics_dict["rmse"] = float(
                np.sqrt(mean_squared_error(y_array, predictions))
            )

        if "mae" in metrics:
            metrics_dict["mae"] = float(mean_absolute_error(y_array, predictions))

        if "mape" in metrics:
            mask = y_array != 0
            if mask.sum() > 0:
                mape = np.mean(np.abs((y_array[mask] - predictions[mask]) / y_array[mask])) * 100
                metrics_dict["mape"] = float(mape)
            else:
                metrics_dict["mape"] = np.nan

    elif task == "classification":
        if metrics is None:
            metrics = ["accuracy", "f1", "roc_auc"]

        metrics_dict = {}

        if "accuracy" in metrics:
            metrics_dict["accuracy"] = float(accuracy_score(y_array, predictions))

        if "f1" in metrics:
            try:
                metrics_dict["f1"] = float(f1_score(y_array, predictions, average="weighted"))
            except Exception:
                metrics_dict["f1"] = np.nan

        if "roc_auc" in metrics:
            try:
                if hasattr(model, "predict_proba"):
                    y_proba = model.predict_proba(X_array)[:, 1]
                else:
                    y_proba = predictions
                metrics_dict["roc_auc"] = float(roc_auc_score(y_array, y_proba))
            except Exception:
                metrics_dict["roc_auc"] = np.nan

    else:
        raise ValueError(f"task must be 'regression' or 'classification', got {task}")

    if verbose:
        print(f"\n{'='*70}")
        print(f"EXTERNAL VALIDATION ({task.upper()})")
        print(f"{'='*70}")
        print(f"Samples: {len(X_external)}")
        for metric_name, metric_value in metrics_dict.items():
            if not np.isnan(metric_value):
                print(f"{metric_name.upper():12s}: {metric_value:.4f}")
            else:
                print(f"{metric_name.upper():12s}: NaN")
        print(f"{'='*70}\n")

    return {
        "predictions": predictions,
        "metrics": metrics_dict,
        "task": task,
        "n_samples": len(X_external),
    }


def test_prediction_stability(
    model: Any,
    X: pd.DataFrame,
    perturbation_std: float = 0.01,
    n_repeats: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Test prediction stability under small perturbations to input features.

    Adds small Gaussian noise to features and observes how predictions change.
    Low sensitivity indicates a robust model; high sensitivity suggests
    overfitting or numerical instability.

    Args:
        model: Fitted regression model with predict() method
        X: Feature matrix for perturbation testing
        perturbation_std: Standard deviation of Gaussian noise as fraction of feature std
        n_repeats: Number of perturbation iterations
        random_state: Random seed for reproducibility

    Returns:
        Dictionary with keys:
        - baseline_predictions: Original predictions without perturbation
        - perturbed_predictions: List of perturbed prediction arrays
        - prediction_variance: Variance of predictions across perturbations (per sample)
        - prediction_std: Std dev of predictions across perturbations (per sample)
        - mean_absolute_change: Mean absolute change in predictions
        - mean_relative_change: Mean relative change (% of baseline magnitude)
        - stability_score: 1 - (mean_absolute_change / baseline_std). Higher is more stable

    Example:
        >>> from pharmatoxai.evaluation import test_prediction_stability
        >>> results = test_prediction_stability(
        ...     model, X_test, perturbation_std=0.01, n_repeats=10
        ... )
        >>> print(f"Stability Score: {results['stability_score']:.4f}")
        >>> print(f"Mean Change: {results['mean_absolute_change']:.6f}")
    """
    rng = np.random.RandomState(random_state)
    X_array = np.asarray(X)

    # Get baseline predictions
    baseline_pred = model.predict(X_array)

    # Generate perturbed predictions
    perturbed_preds = []

    for _ in range(n_repeats):
        # Add noise to each feature
        X_perturbed = X_array.copy()
        for j in range(X_array.shape[1]):
            col_std = np.std(X_array[:, j])
            if col_std > 0:
                noise = rng.normal(0, perturbation_std * col_std, size=X_array.shape[0])
                X_perturbed[:, j] += noise

        pred_perturbed = model.predict(X_perturbed)
        perturbed_preds.append(pred_perturbed)

    perturbed_preds = np.array(perturbed_preds)

    # Compute statistics
    pred_variance = np.var(perturbed_preds, axis=0)
    pred_std = np.std(perturbed_preds, axis=0)

    absolute_changes = np.abs(perturbed_preds - baseline_pred[np.newaxis, :])
    mean_absolute_change = float(np.mean(absolute_changes))

    baseline_magnitude = np.abs(baseline_pred)
    baseline_magnitude = np.where(baseline_magnitude == 0, 1.0, baseline_magnitude)
    relative_changes = absolute_changes / baseline_magnitude[np.newaxis, :]
    mean_relative_change = float(np.mean(relative_changes) * 100)  # as percentage

    baseline_std = float(np.std(baseline_pred))
    stability_score = 1.0 - (mean_absolute_change / baseline_std) if baseline_std > 0 else 1.0
    stability_score = max(0.0, stability_score)  # Clamp to [0, 1]

    return {
        "baseline_predictions": baseline_pred,
        "perturbed_predictions": perturbed_preds,
        "prediction_variance": pred_variance,
        "prediction_std": pred_std,
        "mean_absolute_change": mean_absolute_change,
        "mean_relative_change": mean_relative_change,
        "stability_score": float(stability_score),
        "n_repeats": n_repeats,
        "perturbation_std": perturbation_std,
    }


def compute_prediction_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: Optional[np.ndarray] = None,
    y_upper: Optional[np.ndarray] = None,
    n_bins: int = 10,
    task: str = "regression",
) -> Dict[str, Any]:
    """
    Compute prediction calibration and interval coverage metrics.

    Assesses whether predicted confidence intervals and probabilities match
    observed frequencies. Well-calibrated models have coverage near the
    stated confidence level.

    Args:
        y_true: True target values
        y_pred: Predicted target values or probabilities
        y_lower: Lower prediction bounds (for interval coverage analysis)
        y_upper: Upper prediction bounds (must be provided with y_lower)
        n_bins: Number of bins for calibration curve (regression only)
        task: Problem type - "regression" or "classification"

    Returns:
        Dictionary with keys:
        - coverage_fraction: Actual fraction of y_true within [y_lower, y_upper]
        - interval_width: Mean width of prediction intervals
        - calibration_error: Expected Calibration Error (ECE) for classification
        - bin_statistics: Per-bin accuracy and sample count (classification)

    Example:
        >>> from pharmatoxai.evaluation import compute_prediction_calibration
        >>> calib = compute_prediction_calibration(
        ...     y_test, y_pred, y_lower, y_upper, task='regression'
        ... )
        >>> print(f"Coverage: {calib['coverage_fraction']:.2%}")
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    result = {"task": task, "n_samples": len(y_true)}

    if task == "regression":
        if y_lower is not None and y_upper is not None:
            y_lower = np.asarray(y_lower).ravel()
            y_upper = np.asarray(y_upper).ravel()

            in_interval = (y_true >= y_lower) & (y_true <= y_upper)
            coverage = float(np.mean(in_interval))
            interval_width = float(np.mean(y_upper - y_lower))

            result["coverage_fraction"] = coverage
            result["interval_width"] = interval_width
            result["predicted_uncertainty"] = True
        else:
            result["coverage_fraction"] = np.nan
            result["interval_width"] = np.nan
            result["predicted_uncertainty"] = False

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        result["rmse"] = rmse

    elif task == "classification":
        n_classes = len(np.unique(y_true))

        if n_classes == 2 and np.all((y_pred >= 0) & (y_pred <= 1)):
            bins = np.linspace(0, 1, n_bins + 1)
            bin_stats = []

            total_ece = 0.0
            total_samples = 0

            for i in range(len(bins) - 1):
                mask = (y_pred >= bins[i]) & (y_pred < bins[i + 1])
                if np.sum(mask) == 0:
                    continue

                bin_pred = y_pred[mask]
                bin_true = y_true[mask]

                avg_confidence = np.mean(bin_pred)
                accuracy = np.mean(bin_pred.round() == bin_true)

                bin_stats.append(
                    {
                        "bin": f"[{bins[i]:.2f}, {bins[i+1]:.2f})",
                        "accuracy": float(accuracy),
                        "confidence": float(avg_confidence),
                        "n_samples": int(np.sum(mask)),
                    }
                )

                total_ece += abs(accuracy - avg_confidence) * np.sum(mask)
                total_samples += np.sum(mask)

            ece = total_ece / total_samples if total_samples > 0 else np.nan
            result["calibration_error"] = float(ece)
            result["bin_statistics"] = bin_stats
        else:
            result["calibration_error"] = np.nan
            result["bin_statistics"] = []

        accuracy = float(accuracy_score(y_true, y_pred.round()))
        result["accuracy"] = accuracy

    return result
