"""
Model evaluation utilities including regression metrics and Applicability Domain (AD).
"""

from typing import Dict, Tuple, Any
import logging
import numpy as np
import pandas as pd
import time
from scipy import stats
from scipy.stats import chi2

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import MinCovDet

logger = logging.getLogger(__name__)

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


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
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
        "Pearson_R": pearson_r,
        "Spearman_R": spearman_r,
    }


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """
    Evaluate a fitted model on a test set.

    Example:
        metrics = evaluate_model(model, X_test, y_test)
    """
    y_pred = model.predict(X_test)
    return calculate_metrics(y_test.values, y_pred)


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


def mahalanobis2_robust(Z_ref: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """
    Compute robust Mahalanobis distance using MinCovDet.

    Example:
        md2 = mahalanobis2_robust(Z_train, Z_test)
    """
    mcd = MinCovDet().fit(Z_ref)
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
) -> Dict[str, float]:
    """
    Calibrate AD thresholds from training data.

    Example:
        thresholds = calibrate_ad_thresholds(Z_train, alpha=0.975, k=5)
    """
    p = Z_train.shape[1]

    T2 = hotelling_T2(Z_train, Z_train)
    MD2 = mahalanobis2_robust(Z_train, Z_train)
    KNN = knn_mean_distance(Z_train, Z_train, k=k)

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
) -> pd.DataFrame:
    """
    Compute AD distances and binary flags for the test set.

    Example:
        flags = applicability_domain_flags(Z_train, Z_test, thresholds, k=5)
    """
    T2 = hotelling_T2(Z_train, Z_test)
    MD2 = mahalanobis2_robust(Z_train, Z_test)
    KNN = knn_mean_distance(Z_train, Z_test, k=k)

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
):
    X = X.apply(lambda s: pd.to_numeric(s, errors="coerce"))

    # eliminar columnas con demasiados NaN
    X = X.loc[:, X.isna().mean() <= max_nan_ratio]

    # eliminar columnas casi constantes
    variances = X.var(skipna=True)
    X = X.loc[:, variances > var_threshold]

    # eliminar inf
    X = X.replace([np.inf, -np.inf], np.nan)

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
    )

    # ------------------------
    # 2. Align TEST
    # ------------------------
    X_test_clean = X_test[X_train_clean.columns]

    # Impute remaining NaN using TRAIN medians
    medians = X_train_clean.median()
    X_train_clean = X_train_clean.fillna(medians)
    X_test_clean = X_test_clean.fillna(medians)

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

    thresholds = calibrate_ad_thresholds(
        Z_train,
        alpha=alpha,
        k=k,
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
    )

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
        "train_features": X_train_clean.columns.tolist(),
        "n_pca_components": Z_train.shape[1],
    }

    return ad_flags, thresholds, artifacts


# def williams_plot(
#     X_train,
#     y_train,
#     X_test,
#     y_test,
#     y_pred_train,
#     y_pred_test,
#     pca_variance: float = 0.95,
# ):
#     """
#     Standard Williams Plot for QSAR Applicability Domain.
# 
#     The function automatically switches to PCA space if the original
#     feature space is ill-conditioned.
#     """
# 
#     import numpy as np
#     import matplotlib.pyplot as plt
#     from sklearn.preprocessing import StandardScaler
#     from sklearn.decomposition import PCA
#     from numpy.linalg import pinv, LinAlgError
# 
#     # --------------------
#     # Scale (TRAIN ONLY)
#     # --------------------
# 
#     X_train = X_train.replace([np.inf, -np.inf], np.nan)
#     X_test = X_test.replace([np.inf, -np.inf], np.nan)
# 
#     median = X_train.median()
#     X_train = X_train.fillna(median)
#     X_test = X_test.fillna(median)
# 
#     var = X_train.var()
#     keep = var > 1e-8
#     X_train = X_train.loc[:, keep]
#     X_test = X_test.loc[:, keep]
# 
#     scaler = StandardScaler()
#     Xtr_scaled = scaler.fit_transform(X_train)
#     Xte_scaled = scaler.transform(X_test)
# 
#     # --------------------
#     # Try leverage in original space
#     # --------------------
#     use_pca = False
# 
#     try:
#         n_train, n_features = Xtr_scaled.shape
#         XTX_inv = pinv(Xtr_scaled.T @ Xtr_scaled, rcond=1e-10)
# 
#         h_train = np.sum(Xtr_scaled @ XTX_inv * Xtr_scaled, axis=1)
#         h_test = np.sum(Xte_scaled @ XTX_inv * Xte_scaled, axis=1)
# 
#     except (LinAlgError, ValueError, FloatingPointError):
#         use_pca = True
# 
#     # --------------------
#     # Fallback: PCA space (robust)
#     # --------------------
#     if use_pca:
#         pca = PCA(n_components=pca_variance, svd_solver="full")
#         Xtr_pca = pca.fit_transform(Xtr_scaled)
#         Xte_pca = pca.transform(Xte_scaled)
# 
#         n_train, n_features = Xtr_pca.shape
#         XTX_inv = pinv(Xtr_pca.T @ Xtr_pca, rcond=1e-10)
# 
#         h_train = np.sum(Xtr_pca @ XTX_inv * Xtr_pca, axis=1)
#         h_test = np.sum(Xte_pca @ XTX_inv * Xte_pca, axis=1)
# 
#     # --------------------
#     # Standardized residuals
#     # --------------------
#     rmse_train = np.sqrt(np.mean((y_train - y_pred_train) ** 2))
#     std_res_test = (y_test - y_pred_test) / rmse_train
# 
#     # --------------------
#     # Critical limits
#     # --------------------
#     h_star = 3 * (n_features + 1) / n_train
#     res_lim = 2.5
# 
#     # --------------------
#     # Plot
#     # --------------------
#     fig, ax = plt.subplots(figsize=(9, 7))
# 
#     ax.scatter(
#         h_train,
#         np.zeros_like(h_train),
#         c="lightgray",
#         s=30,
#         alpha=0.6,
#         label="Training set",
#         zorder=1,
#     )
# 
#     ax.scatter(
#         h_test,
#         std_res_test,
#         c="tab:blue",
#         s=70,
#         edgecolor="black",
#         linewidth=0.5,
#         label="Test set",
#         zorder=2,
#     )
# 
#     ax.axvline(h_star, color="red", ls="--", lw=2, label=f"h* = {h_star:.3f}")
#     ax.axhline(res_lim, color="red", ls="--", lw=2)
#     ax.axhline(-res_lim, color="red", ls="--", lw=2)
# 
#     ax.fill_betweenx(
#         [-res_lim, res_lim],
#         0,
#         h_star,
#         color="green",
#         alpha=0.08,
#         label="AD region",
#     )
# 
#     title_suffix = " (PCA space)" if use_pca else " (original space)"
#     ax.set_title(f"Williams Plot – QSAR Applicability Domain{title_suffix}")
# 
#     ax.set_xlabel("Leverage $h_{ii}$")
#     ax.set_ylabel("Standardized residuals")
#     ax.legend()
#     ax.grid(alpha=0.3)
# 
#     plt.tight_layout()
#     plt.show()
# 
#     return h_train, h_test, std_res_test, h_star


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
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }

    if proba is not None:
        from sklearn.metrics import roc_auc_score

        metrics["AUC"] = roc_auc_score(y_true, proba)

    return metrics
