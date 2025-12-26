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
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, explained_variance_score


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
    elif model_type.lower() == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(random_state=42, n_jobs=-1, **kwargs)
    elif model_type.lower() == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(random_seed=42, verbose=0, **kwargs)
    elif model_type.lower() == "ridge":
        from sklearn.linear_model import Ridge
        model = Ridge(**kwargs)
    elif model_type.lower() == "lasso":
        from sklearn.linear_model import Lasso
        model = Lasso(**kwargs)
    elif model_type.lower() == "linear_regression":
        from sklearn.linear_model import LinearRegression
        model = LinearRegression(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    model.fit(X_train, y_train)
    
    print(f"Trained {model_type} model")
    
    return model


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
    """
    # Get base model
    if model_type.lower() == "xgboost":
        base_model = XGBRegressor(random_state=42)
    elif model_type.lower() == "svr":
        base_model = SVR()
    elif model_type.lower() == "lgbm":
        base_model = LGBMRegressor(random_state=42, verbose=-1)
    elif model_type.lower() == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        base_model = RandomForestRegressor(random_state=42)
    elif model_type.lower() == "catboost":
        from catboost import CatBoostRegressor
        base_model = CatBoostRegressor(random_seed=42, verbose=0)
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
        raise ValueError("Parameter grid is empty. Please provide valid hyperparameters for grid search.")
    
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
