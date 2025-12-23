"""
Model training utilities with GridSearch and cross-validation.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


def get_default_params(model_type: str) -> Dict[str, list]:
    """
    Get default hyperparameter grids for different models.
    
    Args:
        model_type: Type of model ('xgboost', 'svr', or 'lgbm')
        
    Returns:
        Dictionary of hyperparameter grids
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
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "xgboost",
    **kwargs,
) -> Any:
    """
    Train a regression model.
    
    Args:
        X_train: Training features
        y_train: Training target
        model_type: Type of model ('xgboost', 'svr', or 'lgbm')
        **kwargs: Additional model parameters
        
    Returns:
        Trained model
    """
    if model_type.lower() == "xgboost":
        model = XGBRegressor(random_state=42, n_jobs=-1, **kwargs)
    elif model_type.lower() == "svr":
        model = SVR(**kwargs)
    elif model_type.lower() == "lgbm":
        model = LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    model.fit(X_train, y_train)
    
    print(f"Trained {model_type} model")
    
    return model


def grid_search_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "xgboost",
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
    """
    # Get base model
    if model_type.lower() == "xgboost":
        base_model = XGBRegressor(random_state=42)
    elif model_type.lower() == "svr":
        base_model = SVR()
    elif model_type.lower() == "lgbm":
        base_model = LGBMRegressor(random_state=42, verbose=-1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Use default param grid if not provided
    if param_grid is None:
        param_grid = get_default_params(model_type)
    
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
    scoring: str = "neg_mean_squared_error",
) -> np.ndarray:
    """
    Perform cross-validation on a model.
    
    Args:
        model: Model to validate
        X: Feature dataframe
        y: Target series
        cv: Number of cross-validation folds
        scoring: Scoring metric
        
    Returns:
        Array of cross-validation scores
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    
    print(f"Cross-validation scores ({cv}-fold):")
    print(f"  Mean: {-scores.mean():.4f}")
    print(f"  Std: {scores.std():.4f}")
    
    return scores
