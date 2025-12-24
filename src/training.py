"""
Model training utilities with cross-validation and hyperparameter search.

This module provides simple functions for training regression models.
Supports MLR, SVR, XGBoost, and LightGBM with optional GridSearchCV.
"""

from typing import Optional
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV, KFold
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


def get_model(model_name: str, random_state: Optional[int] = None):
    """
    Return an untrained sklearn-compatible estimator.
    
    Args:
        model_name: Name of the model ("mlr", "svr", "xgb", "lgbm")
        random_state: Random state for reproducibility (if applicable)
        
    Returns:
        Untrained sklearn-compatible estimator
        
    Raises:
        ValueError: If model_name is not supported
    """
    if model_name == "mlr":
        return LinearRegression()
    elif model_name == "svr":
        return SVR()
    elif model_name == "xgb":
        kwargs = {"random_state": random_state} if random_state is not None else {}
        return XGBRegressor(**kwargs)
    elif model_name == "lgbm":
        kwargs = {"verbose": -1}
        if random_state is not None:
            kwargs["random_state"] = random_state
        return LGBMRegressor(**kwargs)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def get_default_param_grid(model_name: str) -> dict:
    """
    Return a default parameter grid for GridSearchCV.
    
    Args:
        model_name: Name of the model ("mlr", "svr", "xgb", "lgbm")
        
    Returns:
        Dictionary with parameter grid
        
    Raises:
        ValueError: If model_name is not supported
    """
    if model_name == "mlr":
        return {}
    elif model_name == "svr":
        return {
            "C": [0.1, 1.0, 10.0],
            "kernel": ["rbf", "linear"],
            "epsilon": [0.01, 0.1]
        }
    elif model_name == "xgb":
        return {
            "n_estimators": [100, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.01, 0.1]
        }
    elif model_name == "lgbm":
        return {
            "n_estimators": [100, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.01, 0.1],
            "num_leaves": [31, 63]
        }
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    param_grid: Optional[dict] = None,
    cv: int = 5,
    scoring: str = "neg_root_mean_squared_error",
    use_grid: bool = True,
    random_state: int = 42
) -> dict:
    """
    Train a model with cross-validation and optional hyperparameter search.
    
    Args:
        X: Feature DataFrame (preprocessed and numeric)
        y: Target Series (numeric)
        model_name: Name of the model ("mlr", "svr", "xgb", "lgbm")
        param_grid: Parameter grid for GridSearchCV (uses default if None)
        cv: Number of cross-validation folds
        scoring: Scoring metric for GridSearchCV
        use_grid: Whether to use GridSearchCV
        random_state: Random state for reproducibility
        
    Returns:
        Dictionary with:
            - "model": fitted estimator
            - "cv_results": cv_results_ from GridSearchCV or None
            - "best_params": best parameters from GridSearchCV or None
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    if use_grid:
        if param_grid is None:
            param_grid = get_default_param_grid(model_name)
        
        base_model = get_model(model_name, random_state=random_state)
        
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=kfold,
            scoring=scoring,
            n_jobs=-1
        )
        
        grid_search.fit(X, y)
        
        return {
            "model": grid_search.best_estimator_,
            "cv_results": grid_search.cv_results_,
            "best_params": grid_search.best_params_
        }
    else:
        model = get_model(model_name, random_state=random_state)
        model.fit(X, y)
        
        return {
            "model": model,
            "cv_results": None,
            "best_params": None
        }
