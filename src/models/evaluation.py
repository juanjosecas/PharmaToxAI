"""
Model evaluation utilities including R2, RMSE, CCC, and Applicability Domain.
"""

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression metrics including R2, RMSE, MAE, and CCC.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        
    Returns:
        Dictionary of metric names and values
    """
    # R-squared
    r2 = r2_score(y_true, y_pred)
    
    # RMSE (Root Mean Squared Error)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAE (Mean Absolute Error)
    mae = mean_absolute_error(y_true, y_pred)
    
    # CCC (Concordance Correlation Coefficient)
    ccc = concordance_correlation_coefficient(y_true, y_pred)
    
    # Pearson correlation
    pearson_r, _ = stats.pearsonr(y_true, y_pred)
    
    # Spearman correlation
    spearman_r, _ = stats.spearmanr(y_true, y_pred)
    
    metrics = {
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
        "CCC": ccc,
        "Pearson_R": pearson_r,
        "Spearman_R": spearman_r,
    }
    
    return metrics


def concordance_correlation_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Lin's Concordance Correlation Coefficient (CCC).
    
    CCC measures the agreement between predicted and observed values.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        
    Returns:
        CCC value
    """
    # Mean values
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    
    # Variances
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    
    # Covariance
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    
    # CCC formula
    numerator = 2 * covariance
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    
    if denominator == 0:
        return 0.0
    
    ccc = numerator / denominator
    
    return ccc


def evaluate_model(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, verbose: bool = True
) -> Dict[str, float]:
    """
    Evaluate a trained model on test data.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        verbose: Whether to print results
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = calculate_metrics(y_test.values, y_pred)
    
    if verbose:
        print("\nModel Evaluation Metrics:")
        print("-" * 40)
        for metric, value in metrics.items():
            print(f"{metric:15s}: {value:8.4f}")
        print("-" * 40)
    
    return metrics


def applicability_domain(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    threshold: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assess applicability domain using leverage approach.
    
    Identifies test samples that are outside the model's applicability domain
    based on their leverage (distance from training set).
    
    Args:
        X_train: Training features
        X_test: Test features
        threshold: Leverage threshold (default: 3.0)
        
    Returns:
        Tuple of (leverage values, inside_domain mask)
    """
    # Center the data
    X_train_centered = X_train - X_train.mean()
    X_test_centered = X_test - X_train.mean()
    
    # Calculate covariance matrix
    try:
        cov_matrix = np.cov(X_train_centered.T)
        cov_inv = np.linalg.pinv(cov_matrix)
    except np.linalg.LinAlgError:
        print("Warning: Singular covariance matrix, using pseudo-inverse")
        cov_matrix = np.cov(X_train_centered.T)
        cov_inv = np.linalg.pinv(cov_matrix)
    
    # Calculate leverage for test samples
    # Vectorized calculation for efficiency
    leverages = np.sum((X_test_centered.values @ cov_inv) * X_test_centered.values, axis=1)
    
    # Calculate critical leverage (h*)
    n_train = len(X_train)
    n_features = X_train.shape[1]
    h_star = threshold * (n_features + 1) / n_train
    
    # Determine which samples are inside the domain
    inside_domain = leverages <= h_star
    
    print(f"\nApplicability Domain Analysis:")
    print(f"  Critical leverage (h*): {h_star:.4f}")
    print(f"  Samples inside domain: {np.sum(inside_domain)} ({np.sum(inside_domain)/len(X_test)*100:.1f}%)")
    print(f"  Samples outside domain: {np.sum(~inside_domain)} ({np.sum(~inside_domain)/len(X_test)*100:.1f}%)")
    
    return leverages, inside_domain


def calculate_prediction_intervals(
    model: Any,
    X_test: pd.DataFrame,
    confidence: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate prediction intervals for test samples.
    
    Note: This is a simplified approach for ensemble models with get_booster().
    For more accurate intervals, consider using conformal prediction.
    
    Args:
        model: Trained model
        X_test: Test features
        confidence: Confidence level (default: 0.95)
        
    Returns:
        Tuple of (lower bounds, upper bounds)
    """
    predictions = model.predict(X_test)
    
    # For ensemble models, try to get individual predictions
    # Note: This is a simplified approach and may not work for all model types
    try:
        # For models that support prediction variance (e.g., some sklearn ensembles)
        if hasattr(model, 'estimators_') and len(model.estimators_) > 0:
            # Get predictions from all estimators
            all_predictions = np.array([est.predict(X_test) for est in model.estimators_])
            
            # Calculate standard deviation
            std_predictions = np.std(all_predictions, axis=0)
            
            # Calculate z-score for confidence level
            z_score = stats.norm.ppf((1 + confidence) / 2)
            
            # Calculate intervals
            lower_bound = predictions - z_score * std_predictions
            upper_bound = predictions + z_score * std_predictions
            
            return lower_bound, upper_bound
    except Exception:
        pass
    
    # For other models, return predictions (no intervals available)
    print("Warning: Prediction intervals not available for this model type")
    return predictions, predictions


# for classification tasks, one might implement additional evaluation metrics
# such as accuracy, precision, recall, F1-score, ROC-AUC, etc.

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray = None) -> Dict[str, float]:
    """
    Calculate classification metrics including accuracy, precision, recall, and F1-score.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        proba: Predicted probabilities for positive class (optional)
    Returns:
        Dictionary of metric names and values
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    # You can add more metrics as needed
    # Area Under Curve (AUC) for ROC could be added if probabilities are available
    if proba is not None:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, proba)
        metrics["AUC"] = auc

        # and a list to create ROC curve plots later


    # we can 

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,

    }

    return metrics