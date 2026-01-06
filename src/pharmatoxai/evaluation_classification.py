"""
Model evaluation utilities for classification tasks.

This module provides evaluation functions for classification models,
mirroring the functionality of evaluation.py but adapted for classification problems.
"""

from typing import Dict, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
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
        y_test_encoded = model.transform_labels(y_test if isinstance(y_test, (pd.Series, np.ndarray)) else y_test)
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
