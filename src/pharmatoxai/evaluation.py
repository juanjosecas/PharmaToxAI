"""
Model evaluation utilities including regression and classification metrics, and Applicability Domain (AD).
"""

from typing import Dict, Tuple, Any, Optional
import logging
import numpy as np
import pandas as pd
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
    }


def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
) -> Dict[str, float]:
    """
    Evaluate a fitted model on a set.

    Example:
        metrics = evaluate_model(model, X_test, y_test)
    """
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


def importances_from_model(model, feature_names: list) -> pd.DataFrame:
    """
    Extract feature importances from the model if available.

    Args:
        model: Trained model (can be Pipeline, wrapped model, or standalone)
        feature_names: List of feature names
    Returns:
        DataFrame with feature importances
    """
    

def class_explain_shap(
        model,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        feature_names: list = None,
        max_display: int = 20,
        sample_size: int = 100,
        plot_types: list = ['summary', 'bar', 'waterfall', 'dependence'],
):
    """
    Generate SHAP explanations for a classification model.
    Supports standalone models, wrapped models, and sklearn Pipelines.

    Args:
        model:  Trained model (can be Pipeline, wrapped model, or standalone)
        X_train: Training features for background data
        X_test: Test features to explain
        feature_names: List of feature names
        max_display: Maximum number of features to display
        sample_size: Number of background samples for TreeExplainer
        plot_types:  Types of plots to generate

    Returns:
        Dictionary with SHAP values and explainer
    """

    import shap
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(random_state=42))
    ])

    print(f"{'=' * 60}")
    print(f"🔍 GENERATING SHAP EXPLANATIONS")
    print(f"{'=' * 60}\n")

    # ==========================================
    # STEP 1: Extract the actual model
    # ==========================================
    actual_model = model
    is_pipeline = False

    # Unwrap if it's a custom wrapper
    if hasattr(model, 'model'):
        actual_model = model.model

    # Check if it's a Pipeline
    if isinstance(actual_model, Pipeline):
        print(f"🔧 Detected sklearn Pipeline")
        is_pipeline = True

        # Get the final estimator (the model)
        final_estimator = actual_model.steps[-1][1]
        print(f"   Pipeline steps: {[name for name, _ in actual_model.steps]}")
        print(f"   Final estimator: {type(final_estimator).__name__}")

        # If final estimator is GridSearchCV, unwrap it
        if hasattr(final_estimator, 'best_estimator_'):
            print(f"   Found GridSearchCV, extracting best estimator...")
            final_estimator = final_estimator.best_estimator_

        # Transform the data through the pipeline (excluding final estimator)
        if len(actual_model.steps) > 1:
            print(f"   Transforming data through pipeline preprocessing steps...")
            pipeline_without_model = Pipeline(actual_model.steps[:-1])
            X_train_transformed = pipeline_without_model.transform(X_train)
            X_test_transformed = pipeline_without_model.transform(X_test)
        else:
            X_train_transformed = X_train
            X_test_transformed = X_test

        # Update the model to explain
        actual_model = final_estimator

    else:
        # Not a pipeline, use original data
        X_train_transformed = X_train
        X_test_transformed = X_test

        # If it's GridSearchCV, get best_estimator_
        if hasattr(actual_model, 'best_estimator_'):
            print(f"🔧 Detected GridSearchCV, extracting best estimator...")
            actual_model = actual_model.best_estimator_

    print(f"✅ Model to explain: {type(actual_model).__name__}\n")

    # ==========================================
    # STEP 2: Prepare data
    # ==========================================
    # Convert to numpy if needed
    X_train_array = X_train_transformed.values if isinstance(X_train_transformed, pd.DataFrame) else X_train_transformed
    X_test_array = X_test_transformed.values if isinstance(X_test_transformed, pd.DataFrame) else X_test_transformed

    # Handle feature names for transformed data
    if feature_names is None:
        if isinstance(X_train_transformed, pd.DataFrame):
            feature_names = X_train_transformed.columns.tolist()
        elif isinstance(X_train, pd.DataFrame):
            feature_names = X_train.columns.tolist()
        else:
            feature_names = [f"Feature_{i}" for i in range(X_train_array.shape[1])]

    # If data was transformed and feature names don't match, regenerate them
    if len(feature_names) != X_train_array.shape[1]:
        print(f"⚠️  Feature names mismatch after transformation.")
        print(f"   Original features: {len(feature_names)}, Transformed features: {X_train_array.shape[1]}")
        feature_names = [f"TransformedFeature_{i}" for i in range(X_train_array.shape[1])]

    print(f"📊 Data shape after transformation:")
    print(f"   Train: {X_train_array.shape}")
    print(f"   Test: {X_test_array.shape}")
    print(f"   Features: {len(feature_names)}\n")

    # ==========================================
    # STEP 3: Select appropriate explainer
    # ==========================================
    try:
        # Try TreeExplainer first (faster for tree-based models)
        print("Using TreeExplainer (optimized for tree-based models)...")

        # Sample background data for efficiency
        if X_train_array.shape[0] > sample_size:
            background_indices = np.random.choice(
                X_train_array.shape[0],
                size=sample_size,
                replace=False
            )
            background_data = X_train_array[background_indices]
        else:
            background_data = X_train_array

        explainer = shap.TreeExplainer(actual_model)
        shap_values = explainer.shap_values(X_test_array)

    except Exception as e:
        print(f"⚠️  TreeExplainer failed: {e}")
        print("🔄 Falling back to KernelExplainer (slower but works for any model)...")

        # Use a smaller background sample for KernelExplainer
        background_sample = shap.sample(X_train_array, min(50, X_train_array.shape[0]))

        # Define prediction function
        if hasattr(actual_model, 'predict_proba'):
            predict_fn = lambda x: actual_model.predict_proba(x)
        else:
            predict_fn = lambda x: actual_model.predict(x)

        explainer = shap.KernelExplainer(predict_fn, background_sample)

        # Explain a subset of test data
        test_sample_size = min(100, X_test_array.shape[0])
        test_indices = np.random.choice(X_test_array.shape[0], size=test_sample_size, replace=False)
        X_test_sample = X_test_array[test_indices]

        shap_values = explainer.shap_values(X_test_sample)
        X_test_array = X_test_sample  # Update for plotting

    # Determine if multiclass
    is_multiclass = isinstance(shap_values, list) and len(shap_values) > 2

    print(f"✅ SHAP values computed successfully!")
    print(f"   Shape: {shap_values[0].shape if is_multiclass else shap_values.shape}")
    print(f"   Type: {'Multiclass' if is_multiclass else 'Binary'}\n")

    # ==========================================
    # PLOT 1: Summary Plot (Beeswarm)
    # ==========================================
    if 'summary' in plot_types:
        print("📊 Generating Summary Plot...")

        if is_multiclass:
            # For multiclass, show all classes
            for i, class_shap in enumerate(shap_values):
                plt.figure(figsize=(12, 8))
                shap.summary_plot(
                    class_shap,
                    X_test_array,
                    feature_names=feature_names,
                    max_display=max_display,
                    show=False
                )
                plt.title(f'SHAP Summary Plot - Class {i}', fontsize=14, fontweight='bold', pad=15)
                plt.tight_layout()
                plt.show()
        else:
            # For binary, use class 1
            shap_for_plot = shap_values[1] if isinstance(shap_values, list) else shap_values
            shap.summary_plot(
                shap_for_plot,
                X_test_array,
                feature_names=feature_names,
                max_display=max_display,
                show=False
            )
            plt.title('SHAP Summary Plot (Beeswarm)', fontsize=14, fontweight='bold', pad=15)
            plt.tight_layout()
            plt.show()

    # ==========================================
    # PLOT 2: Bar Plot (Mean absolute SHAP values)
    # ==========================================
    if 'bar' in plot_types:
        print("📊 Generating Bar Plot...")

        if is_multiclass:
            for i, class_shap in enumerate(shap_values):
                plt.figure(figsize=(12, 8))
                shap.summary_plot(
                    class_shap,
                    X_test_array,
                    feature_names=feature_names,
                    plot_type="bar",
                    max_display=max_display,
                    show=False
                )
                plt.title(f'SHAP Feature Importance - Class {i}', fontsize=14, fontweight='bold', pad=15)
                plt.tight_layout()
                plt.show()
        else:
            shap_for_plot = shap_values[1] if isinstance(shap_values, list) else shap_values
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_for_plot,
                X_test_array,
                feature_names=feature_names,
                plot_type="bar",
                max_display=max_display,
                show=False
            )
            plt.title('SHAP Feature Importance (Bar)', fontsize=14, fontweight='bold', pad=15)
            plt.tight_layout()
            plt.show()

    # ==========================================
    # PLOT 3: Waterfall Plot (Single Prediction)
    # ==========================================
    if 'waterfall' in plot_types:
        print("📊 Generating Waterfall Plot (first test sample)...")

        if is_multiclass:
            # Show waterfall for first sample, all classes
            for i, class_shap in enumerate(shap_values):
                plt.figure(figsize=(12, 8))
                shap.plots.waterfall(
                    shap.Explanation(
                        values=class_shap[0],
                        base_values=explainer.expected_value[i] if isinstance(explainer.expected_value,
                                                                              list) else explainer.expected_value,
                        data=X_test_array[0],
                        feature_names=feature_names
                    ),
                    max_display=max_display,
                    show=False
                )
                plt.title(f'SHAP Waterfall Plot - Sample 0, Class {i}', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.show()
        else:
            shap_for_plot = shap_values[1] if isinstance(shap_values, list) else shap_values
            base_value = explainer.expected_value[1] if isinstance(explainer.expected_value,
                                                                   list) else explainer.expected_value

            plt.figure(figsize=(12, 8))
            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_for_plot[0],
                    base_values=base_value,
                    data=X_test_array[0],
                    feature_names=feature_names
                ),
                max_display=max_display,
                show=False
            )
            plt.title('SHAP Waterfall Plot - Sample 0', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.show()

    # ==========================================
    # PLOT 4: Dependence Plot (Top 3 features)
    # ==========================================
    if 'dependence' in plot_types:
        print("📊 Generating Dependence Plots (top 3 features)...")

        shap_for_dependence = shap_values[1] if isinstance(shap_values, list) and not is_multiclass else (
            shap_values[0] if is_multiclass else shap_values)

        # Get top features by mean absolute SHAP
        mean_abs_shap = np.abs(shap_for_dependence).mean(axis=0)
        top_indices = np.argsort(mean_abs_shap)[-3:][::-1]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for idx, feature_idx in enumerate(top_indices):
            plt.sca(axes[idx])
            shap.dependence_plot(
                feature_idx,
                shap_for_dependence,
                X_test_array,
                feature_names=feature_names,
                show=False,
                ax=axes[idx]
            )
            axes[idx].set_title(f'Dependence:  {feature_names[feature_idx]}',
                                fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.show()

    # ==========================================
    # Calculate and display feature importance
    # ==========================================
    print(f"\n{'=' * 60}")
    print(f"📊 TOP {max_display} FEATURES BY MEAN |SHAP VALUE|")
    print(f"{'=' * 60}")

    shap_for_importance = shap_values[1] if isinstance(shap_values, list) and not is_multiclass else (
        shap_values[0] if is_multiclass else shap_values)
    mean_abs_shap_values = np.abs(shap_for_importance).mean(axis=0)
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_SHAP': mean_abs_shap_values
    }).sort_values('Mean_Abs_SHAP', ascending=False).head(max_display)

    print(feature_importance_df.to_string(index=False))
    print(f"{'=' * 60}\n")

    return {
        'explainer': explainer,
        'shap_values': shap_values,
        'feature_importance': feature_importance_df,
        'X_test_used': X_test_array,
        'X_train_used': X_train_array,
        'feature_names': feature_names,
        'is_pipeline': is_pipeline,
        'actual_model': actual_model,
    }

    # ==========================================
    # EJEMPLOS DE USO
    # ==========================================

    # Ejemplo 1: Pipeline simple


"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(random_state=42))
])

pipeline.fit(X_train, y_train)

shap_results = explain_model_with_shap(
    model=pipeline,
    X_train=X_train,
    X_test=X_test,
    feature_names=feature_cols,
    max_display=20,
    sample_size=100,
)
"""

# Ejemplo 2: Modelo envuelto (como el tuyo)
"""
shap_results = explain_model_with_shap(
    model=model,  # Tu ClassifierWithLabelEncoder
    X_train=X_train,
    X_test=X_test,
    feature_names=feature_cols,
    max_display=20,
    sample_size=100,
)
"""

# Ejemplo 3: Pipeline con GridSearchCV
"""
from sklearn. model_selection import GridSearchCV

pipeline_with_cv = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid={'n_estimators': [100, 200]},
        cv=3
    ))
])

pipeline_with_cv.fit(X_train, y_train)

shap_results = explain_model_with_shap(
    model=pipeline_with_cv,
    X_train=X_train,
    X_test=X_test,
    feature_names=feature_cols,
)
"""

import shap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def explain_regression_with_shap(
        model,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series = None,
        feature_names: list = None,
        max_display: int = 20,
        sample_size: int = 100,
        plot_types: list = ['summary', 'bar', 'waterfall', 'dependence'],
        n_samples_waterfall: int = 5,
):
    """
    Generate SHAP explanations for a regression model.
    Supports standalone models, wrapped models, and sklearn Pipelines.

    Args:
        model:  Trained regression model (can be Pipeline, wrapped model, or standalone)
        X_train: Training features for background data
        X_test: Test features to explain
        y_test: True values for test set (optional, for comparison)
        feature_names: List of feature names
        max_display: Maximum number of features to display
        sample_size: Number of background samples for TreeExplainer
        plot_types: Types of plots to generate
        n_samples_waterfall: Number of samples to show in waterfall plots

    Returns:
        Dictionary with SHAP values and explainer
    """

    print(f"{'=' * 60}")
    print(f"🔍 GENERATING SHAP EXPLANATIONS FOR REGRESSION")
    print(f"{'=' * 60}\n")

    # ==========================================
    # STEP 1: Extract the actual model
    # ==========================================
    actual_model = model
    is_pipeline = False

    # Unwrap if it's a custom wrapper
    if hasattr(model, 'model'):
        actual_model = model.model

    # Check if it's a Pipeline
    if isinstance(actual_model, Pipeline):
        print(f"🔧 Detected sklearn Pipeline")
        is_pipeline = True

        # Get the final estimator (the model)
        final_estimator = actual_model.steps[-1][1]
        print(f"   Pipeline steps: {[name for name, _ in actual_model.steps]}")
        print(f"   Final estimator: {type(final_estimator).__name__}")

        # If final estimator is GridSearchCV, unwrap it
        if hasattr(final_estimator, 'best_estimator_'):
            print(f"   Found GridSearchCV, extracting best estimator...")
            final_estimator = final_estimator.best_estimator_

        # Transform the data through the pipeline (excluding final estimator)
        if len(actual_model.steps) > 1:
            print(f"   Transforming data through pipeline preprocessing steps...")
            pipeline_without_model = Pipeline(actual_model.steps[:-1])
            X_train_transformed = pipeline_without_model.transform(X_train)
            X_test_transformed = pipeline_without_model.transform(X_test)
        else:
            X_train_transformed = X_train
            X_test_transformed = X_test

        # Update the model to explain
        actual_model = final_estimator

    else:
        # Not a pipeline, use original data
        X_train_transformed = X_train
        X_test_transformed = X_test

        # If it's GridSearchCV, get best_estimator_
        if hasattr(actual_model, 'best_estimator_'):
            print(f"🔧 Detected GridSearchCV, extracting best estimator...")
            actual_model = actual_model.best_estimator_

    print(f"✅ Model to explain: {type(actual_model).__name__}\n")

    # ==========================================
    # STEP 2: Prepare data
    # ==========================================
    # Convert to numpy if needed
    X_train_array = X_train_transformed.values if isinstance(X_train_transformed, pd.DataFrame) else X_train_transformed
    X_test_array = X_test_transformed.values if isinstance(X_test_transformed, pd.DataFrame) else X_test_transformed

    # Handle feature names for transformed data
    if feature_names is None:
        if isinstance(X_train_transformed, pd.DataFrame):
            feature_names = X_train_transformed.columns.tolist()
        elif isinstance(X_train, pd.DataFrame):
            feature_names = X_train.columns.tolist()
        else:
            feature_names = [f"Feature_{i}" for i in range(X_train_array.shape[1])]

    # If data was transformed and feature names don't match, regenerate them
    if len(feature_names) != X_train_array.shape[1]:
        print(f"⚠️  Feature names mismatch after transformation.")
        print(f"   Original features: {len(feature_names)}, Transformed features: {X_train_array.shape[1]}")
        feature_names = [f"TransformedFeature_{i}" for i in range(X_train_array.shape[1])]

    print(f"📊 Data shape after transformation:")
    print(f"   Train: {X_train_array.shape}")
    print(f"   Test: {X_test_array.shape}")
    print(f"   Features: {len(feature_names)}\n")

    # ==========================================
    # STEP 3: Select appropriate explainer
    # ==========================================
    try:
        # Try TreeExplainer first (faster for tree-based models)
        print("🌳 Using TreeExplainer (optimized for tree-based models)...")

        # Sample background data for efficiency
        if X_train_array.shape[0] > sample_size:
            background_indices = np.random.choice(
                X_train_array.shape[0],
                size=sample_size,
                replace=False
            )
            background_data = X_train_array[background_indices]
        else:
            background_data = X_train_array

        explainer = shap.TreeExplainer(actual_model)
        shap_values = explainer.shap_values(X_test_array)

    except Exception as e:
        print(f"⚠️  TreeExplainer failed: {e}")
        print("🔄 Falling back to KernelExplainer (slower but works for any model)...")

        # Use a smaller background sample for KernelExplainer
        background_sample = shap.sample(X_train_array, min(50, X_train_array.shape[0]))

        # Define prediction function for regression
        predict_fn = lambda x: actual_model.predict(x)

        explainer = shap.KernelExplainer(predict_fn, background_sample)

        # Explain a subset of test data
        test_sample_size = min(100, X_test_array.shape[0])
        test_indices = np.random.choice(X_test_array.shape[0], size=test_sample_size, replace=False)
        X_test_sample = X_test_array[test_indices]

        shap_values = explainer.shap_values(X_test_sample)
        X_test_array = X_test_sample  # Update for plotting

        # Update y_test if provided
        if y_test is not None:
            y_test = y_test.iloc[test_indices] if hasattr(y_test, 'iloc') else y_test[test_indices]

    print(f"✅ SHAP values computed successfully!")
    print(f"   Shape: {shap_values.shape}")
    print(f"   Type:  Regression\n")

    # Get predictions
    y_pred = actual_model.predict(X_test_array)

    # ==========================================
    # PLOT 1: Summary Plot (Beeswarm)
    # ==========================================
    if 'summary' in plot_types:
        print("📊 Generating Summary Plot...")
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            X_test_array,
            feature_names=feature_names,
            max_display=max_display,
            show=False
        )
        plt.title('SHAP Summary Plot (Beeswarm) - Regression', fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.show()

    # ==========================================
    # PLOT 2: Bar Plot (Mean absolute SHAP values)
    # ==========================================
    if 'bar' in plot_types:
        print("📊 Generating Bar Plot...")
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            X_test_array,
            feature_names=feature_names,
            plot_type="bar",
            max_display=max_display,
            show=False
        )
        plt.title('SHAP Feature Importance (Bar) - Regression', fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.show()

    # ==========================================
    # PLOT 3: Waterfall Plots (Multiple Samples)
    # ==========================================
    if 'waterfall' in plot_types:
        print(f"📊 Generating Waterfall Plots (first {n_samples_waterfall} samples)...")

        n_plots = min(n_samples_waterfall, len(X_test_array))

        # Select samples:  best, worst, and median predictions (if y_test provided)
        if y_test is not None:
            y_test_array = y_test.values if hasattr(y_test, 'values') else y_test
            errors = np.abs(y_pred - y_test_array)

            # Get indices for best, worst, and middle predictions
            best_idx = np.argmin(errors)
            worst_idx = np.argmax(errors)
            median_idx = np.argsort(errors)[len(errors) // 2]

            # Add random samples if needed
            sample_indices = [best_idx, worst_idx, median_idx]
            while len(sample_indices) < n_plots:
                random_idx = np.random.randint(0, len(X_test_array))
                if random_idx not in sample_indices:
                    sample_indices.append(random_idx)

            sample_labels = ['Best Prediction', 'Worst Prediction', 'Median Prediction'] + \
                            [f'Random Sample {i}' for i in range(len(sample_indices) - 3)]
        else:
            # Just use first n samples
            sample_indices = list(range(n_plots))
            sample_labels = [f'Sample {i}' for i in sample_indices]

        for idx, label in zip(sample_indices[: n_plots], sample_labels[: n_plots]):
            plt.figure(figsize=(12, 8))

            base_value = explainer.expected_value

            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_values[idx],
                    base_values=base_value,
                    data=X_test_array[idx],
                    feature_names=feature_names
                ),
                max_display=max_display,
                show=False
            )

            title = f'SHAP Waterfall Plot - {label}'
            if y_test is not None:
                y_test_array = y_test.values if hasattr(y_test, 'values') else y_test
                title += f'\nTrue: {y_test_array[idx]:. 3f}, Predicted: {y_pred[idx]:.3f}, Error: {abs(y_test_array[idx] - y_pred[idx]):.3f}'
            else:
                title += f'\nPredicted: {y_pred[idx]:.3f}'

            plt.title(title, fontsize=12, fontweight='bold')
            plt.tight_layout()
            plt.show()

    # ==========================================
    # PLOT 4: Dependence Plots (Top 3 features)
    # ==========================================
    if 'dependence' in plot_types:
        print("📊 Generating Dependence Plots (top 3 features)...")

        # Get top features by mean absolute SHAP
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_indices = np.argsort(mean_abs_shap)[-3:][::-1]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for idx, feature_idx in enumerate(top_indices):
            plt.sca(axes[idx])
            shap.dependence_plot(
                feature_idx,
                shap_values,
                X_test_array,
                feature_names=feature_names,
                show=False,
                ax=axes[idx]
            )
            axes[idx].set_title(f'Dependence:  {feature_names[feature_idx]}',
                                fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.show()

    # ==========================================
    # PLOT 5: Scatter Plot - Predicted vs SHAP Sum
    # ==========================================
    if 'scatter' in plot_types:
        print("📊 Generating Prediction vs SHAP Sum Plot...")

        base_value = explainer.expected_value
        shap_sum = shap_values.sum(axis=1) + base_value

        plt.figure(figsize=(10, 8))
        plt.scatter(y_pred, shap_sum, alpha=0.5, s=30)

        # Add diagonal line
        min_val = min(y_pred.min(), shap_sum.min())
        max_val = max(y_pred.max(), shap_sum.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Match')

        plt.xlabel('Model Prediction', fontsize=12, fontweight='bold')
        plt.ylabel('Base Value + SHAP Sum', fontsize=12, fontweight='bold')
        plt.title('Model Predictions vs SHAP Explanations', fontsize=14, fontweight='bold', pad=15)
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

        # Calculate correlation
        correlation = np.corrcoef(y_pred, shap_sum)[0, 1]
        print(f"   Correlation (Pred vs SHAP): {correlation:.4f}")
        if correlation > 0.99:
            print("   ✅ Excellent match - SHAP explanations are consistent with predictions")
        elif correlation > 0.95:
            print("   ✅ Good match - SHAP explanations are reliable")
        else:
            print("   ⚠️  Lower correlation - may indicate numerical issues")

    # ==========================================
    # PLOT 6: Actual vs Predicted with SHAP coloring
    # ==========================================
    if 'actual_vs_pred' in plot_types and y_test is not None:
        print("📊 Generating Actual vs Predicted Plot...")

        y_test_array = y_test.values if hasattr(y_test, 'values') else y_test

        # Color by most influential feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_feature_idx = np.argmax(mean_abs_shap)
        color_values = X_test_array[:, top_feature_idx]

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(y_test_array, y_pred, c=color_values, cmap='viridis',
                              alpha=0.6, s=50, edgecolors='black', linewidth=0.5)

        # Add diagonal line
        min_val = min(y_test_array.min(), y_pred.min())
        max_val = max(y_test_array.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

        plt.xlabel('Actual Values', fontsize=12, fontweight='bold')
        plt.ylabel('Predicted Values', fontsize=12, fontweight='bold')
        plt.title(f'Actual vs Predicted (colored by {feature_names[top_feature_idx]})',
                  fontsize=14, fontweight='bold', pad=15)

        cbar = plt.colorbar(scatter)
        cbar.set_label(feature_names[top_feature_idx], rotation=270, labelpad=20, fontweight='bold')

        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

        # Calculate metrics
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        r2 = r2_score(y_test_array, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test_array, y_pred))
        mae = mean_absolute_error(y_test_array, y_pred)

        print(f"   R² Score: {r2:.4f}")
        print(f"   RMSE: {rmse:.4f}")
        print(f"   MAE: {mae:.4f}")

    # ==========================================
    # Calculate and display feature importance
    # ==========================================
    print(f"\n{'=' * 60}")
    print(f"📊 TOP {max_display} FEATURES BY MEAN |SHAP VALUE|")
    print(f"{'=' * 60}")

    mean_abs_shap_values = np.abs(shap_values).mean(axis=0)
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_SHAP': mean_abs_shap_values
    }).sort_values('Mean_Abs_SHAP', ascending=False).head(max_display)

    print(feature_importance_df.to_string(index=False))
    print(f"{'=' * 60}\n")

    # ==========================================
    # Summary statistics
    # ==========================================
    print(f"{'=' * 60}")
    print(f"📊 SHAP VALUE STATISTICS")
    print(f"{'=' * 60}")
    print(f"Base Value (Expected): {explainer.expected_value:.4f}")
    print(f"SHAP Values Range: [{shap_values.min():.4f}, {shap_values.max():.4f}]")
    print(f"Mean |SHAP|: {np.abs(shap_values).mean():.4f}")
    print(f"Predictions Range: [{y_pred.min():.4f}, {y_pred.max():.4f}]")
    if y_test is not None:
        y_test_array = y_test.values if hasattr(y_test, 'values') else y_test
        print(f"Actual Values Range: [{y_test_array.min():.4f}, {y_test_array.max():.4f}]")
    print(f"{'=' * 60}\n")

    return {
        'explainer': explainer,
        'shap_values': shap_values,
        'feature_importance': feature_importance_df,
        'X_test_used': X_test_array,
        'X_train_used': X_train_array,
        'feature_names': feature_names,
        'predictions': y_pred,
        'base_value': explainer.expected_value,
        'is_pipeline': is_pipeline,
        'actual_model': actual_model,
    }


# ==========================================
# EJEMPLOS DE USO
# ==========================================

# Ejemplo 1: Uso básico con modelo de regresión
"""
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

shap_results = explain_regression_with_shap(
    model=model,
    X_train=X_train,
    X_test=X_test,
    y_test=y_test,
    feature_names=feature_cols,
    max_display=20,
    sample_size=100,
    plot_types=['summary', 'bar', 'waterfall', 'dependence', 'scatter', 'actual_vs_pred']
)
"""

# Ejemplo 2: Con Pipeline
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('regressor', GradientBoostingRegressor(random_state=42))
])

pipeline.fit(X_train, y_train)

shap_results = explain_regression_with_shap(
    model=pipeline,
    X_train=X_train,
    X_test=X_test,
    y_test=y_test,
    feature_names=feature_cols,
    max_display=15,
)
"""

# Ejemplo 3: Con modelo wrapped
"""
shap_results = explain_regression_with_shap(
    model=model,  # Tu modelo wrapped
    X_train=X_train,
    X_test=X_test,
    y_test=y_test,
    feature_names=feature_cols,
    n_samples_waterfall=3,  # Mostrar solo 3 waterfalls
    plot_types=['summary', 'bar', 'dependence']  # Solo estos plots
)
"""

# Acceder a resultados
"""
print("\n📊 Top 10 Most Important Features:")
print(shap_results['feature_importance'].head(10))

print(f"\n📊 Base Value: {shap_results['base_value']:.4f}")
print(f"📊 First Prediction: {shap_results['predictions'][0]:.4f}")
"""