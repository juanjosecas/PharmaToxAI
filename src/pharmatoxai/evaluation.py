"""
Model evaluation utilities including regression metrics and Applicability Domain (AD).
"""

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
import time
from scipy import stats
from scipy.stats import chi2

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import MinCovDet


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

# === the pipelines for AD ====
def applicability_domain(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    alpha: float = 0.975,
    k: int = 5,
    scaler: Any | None = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, float], Any]:
    """
    Full pipeline for Applicability Domain assessment.
    Returns:
        - AD flags for X_test
        - thresholds used
        - scaler used

    example:
    ad_flags, thresholds, scaler = applicability_domain(X_train, X_test, alpha=0.975, k=5)

    We can plot the results:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.hist(ad_flags['T2'], bins=30, alpha=0.7, label='T2')
    plt.axvline(thresholds['T2_emp'], color='r', linestyle='--', label='T2 threshold')
    plt.legend()
    plt.subplot(1,3,2)
    plt.hist(ad_flags['MD2'], bins=30, alpha=0.7, label='MD2')
    plt.axvline(thresholds['MD2'], color='r', linestyle='--', label='MD2 threshold')
    plt.legend()
    plt.subplot(1,3,3)
    plt.hist(ad_flags['kNN'], bins=30, alpha=0.7, label='kNN')
    plt.axvline(thresholds['KNN'], color='r', linestyle='--', label='kNN threshold')
    plt.legend()
    plt.show()
    
    """

    if verbose:
        print("Scaling data...")

    Z_train, Z_test, scaler = scale_train_test(X_train, X_test, scaler)

    if verbose:
        print("Calibrating AD thresholds...")

    thresholds = calibrate_ad_thresholds(Z_train, alpha=alpha, k=k)
    if verbose:
        print("Calculating AD flags...")

    ad_flags = applicability_domain_flags(Z_train, Z_test, thresholds, k=k)

    if verbose:
        print("AD thresholds:")
        for key, val in thresholds.items():
            print(f"  {key}: {val:.4f}")
        
        print("AD summary for test set:")
        print(ad_flags[["T2_flag", "MD2_flag", "kNN_flag"]].sum())
    


    return ad_flags, thresholds, scaler
        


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
