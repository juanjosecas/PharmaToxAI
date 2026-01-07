"""
Model evaluation utilities including regression and classification metrics, and Applicability Domain (AD).
"""

from typing import Dict, Tuple, Any, Optional
import logging
import numpy as np
import pandas as pd
import time
from scipy import stats
from scipy.stats import chi2

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    matthews_corrcoef,
    cohen_kappa_score,
)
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
            "Train_R2": train_metrics["R2"],
            "R2_Gap": r2_gap,
            "Overfitting": overfitting_flag,
        }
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


def evaluate_classification_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    average: str = None,
) -> Dict[str, float]:
    """
    Evaluate a fitted classification model on a test set.
    
    Automatically handles label encoding/decoding when the model uses a label encoder.

    Args:
        model: Trained classifier (with or without label encoding)
        X_test: Test features
        y_test: Test target (in original label space)
        average: Averaging method for multiclass ('binary', 'micro', 'macro', 'weighted').
                 If None, auto-detects based on number of classes.

    Returns:
        Dictionary with classification metrics

    Example:
        metrics = evaluate_classification_model(model, X_test, y_test)
    """
    # Auto-detect average method if not specified
    if average is None:
        n_classes = len(np.unique(y_test))
        average = "binary" if n_classes == 2 else "weighted"
    
    # Handle wrapped models with label encoder
    if hasattr(model, 'transform_labels'):
        # Model is wrapped with ClassifierWithLabelEncoder
        y_test_encoded = model.transform_labels(y_test)
        y_pred_encoded = model.predict_encoded(X_test)
        
        # Get probabilities if available
        y_proba = None
        if hasattr(model, "predict_proba"):
            y_proba_full = model.predict_proba(X_test)
            if y_proba_full.shape[1] == 2:
                y_proba = y_proba_full[:, 1]
            else:
                y_proba = y_proba_full
        
        return calculate_classification_metrics(
            y_test_encoded, y_pred_encoded, y_proba, average=average
        )
    
    # Handle standard sklearn models without encoding
    y_test_array = y_test.values if isinstance(y_test, pd.Series) else y_test
    y_pred = model.predict(X_test)

    # Try to get probabilities if available
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba_full = model.predict_proba(X_test)
        # For binary, take probability of positive class
        if y_proba_full.shape[1] == 2:
            y_proba = y_proba_full[:, 1]
        else:
            y_proba = y_proba_full

    return calculate_classification_metrics(
        y_test_array, y_pred, y_proba, average=average
    )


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
