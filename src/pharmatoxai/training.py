"""
Model training utilities with GridSearch and cross-validation.

This module provides training functions for both regression and classification tasks.
Supports multiple models out-of-the-box with sensible defaults.
"""

from __future__ import annotations

import os
import time
import sklearn
import subprocess
import numpy as np
import pandas as pd

import warnings
from contextlib import nullcontext

from scipy.stats import norm
from datetime import datetime
from typing import Any, Dict, List, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler

# ============================================================
# Helper functions for lazy imports of optional dependencies
# ============================================================


# ============================================================
# Regularization utilities (non-disruptive)
# ============================================================


def _apply_regularization_to_regressor(
    model: Any,
    model_type: str,
    regularization_strength: float | None = None,
) -> Any:
    """
    Apply regularization to a regressor in a non-disruptive way.
    
    Args:
        model: Base estimator from _make_regressor()
        model_type: Type of model (e.g., 'xgboost', 'random_forest')
        regularization_strength: Multiplier for regularization strength (0.1-10.0).
                                None means no additional regularization applied.
    
    Returns:
        Model with updated regularization parameters
    """
    if regularization_strength is None:
        return model
    
    # Clamp to reasonable range to avoid breaking models
    reg_strength = max(0.1, min(10.0, regularization_strength))
    mt = model_type.lower()
    
    # Linear models with alpha-based regularization
    if mt in {"ridge", "lasso", "elasticnet", "huber"}:
        alpha = getattr(model, "alpha", 1.0)
        model.set_params(alpha=alpha * reg_strength)
    
    # Tree-based models: increase depth restrictions and sample minimums
    elif mt in {"random_forest", "extra_trees", "gradient_boosting"}:
        max_depth = getattr(model, "max_depth", 8)
        min_samples_leaf = getattr(model, "min_samples_leaf", 15)
        # Reduce depth and increase min samples with regularization strength
        new_max_depth = max(2, int(max_depth / (1 + reg_strength * 0.5)))
        new_min_samples = min(int(min_samples_leaf * (1 + reg_strength * 0.5)), 50)
        model.set_params(max_depth=new_max_depth, min_samples_leaf=new_min_samples)
    
    # XGBoost: use reg_alpha and reg_lambda
    elif mt == "xgboost":
        reg_alpha = getattr(model, "reg_alpha", 0.5)
        reg_lambda = getattr(model, "reg_lambda", 2.0)
        model.set_params(
            reg_alpha=reg_alpha * reg_strength,
            reg_lambda=reg_lambda * reg_strength,
        )
    
    # LightGBM: use reg_alpha and reg_lambda
    elif mt == "lgbm":
        reg_alpha = getattr(model, "reg_alpha", 0.5)
        reg_lambda = getattr(model, "reg_lambda", 2.0)
        model.set_params(
            reg_alpha=reg_alpha * reg_strength,
            reg_lambda=reg_lambda * reg_strength,
        )
    
    # HistGradientBoosting: use l2_regularization
    elif mt == "hist_gradient_boosting":
        l2_reg = getattr(model, "l2_regularization", 2.0)
        model.set_params(l2_regularization=l2_reg * reg_strength)
    
    # SVR: reduce C parameter to increase regularization
    elif mt == "svr":
        C = getattr(model, "C", 1.0)
        model.set_params(C=C / (1 + reg_strength * 2))
    
    # MLP: increase alpha (L2 regularization)
    elif mt == "mlp":
        alpha = getattr(model, "alpha", 0.001)
        model.set_params(alpha=alpha * (1 + reg_strength * 10))
    
    # KNN: increase n_neighbors for smoother boundaries
    elif mt == "knn":
        n_neighbors = getattr(model, "n_neighbors", 15)
        new_neighbors = min(int(n_neighbors * (1 + reg_strength * 0.5)), 50)
        model.set_params(n_neighbors=new_neighbors)
    
    return model


def _apply_regularization_to_classifier(
    model: Any,
    model_type: str,
    regularization_strength: float | None = None,
) -> Any:
    """
    Apply regularization to a classifier in a non-disruptive way.
    
    Args:
        model: Base estimator from _make_classifier()
        model_type: Type of model (e.g., 'xgboost', 'random_forest')
        regularization_strength: Multiplier for regularization strength (0.1-10.0).
                                None means no additional regularization applied.
    
    Returns:
        Model with updated regularization parameters
    """
    if regularization_strength is None:
        return model
    
    # Clamp to reasonable range
    reg_strength = max(0.1, min(10.0, regularization_strength))
    mt = model_type.lower()
    
    # Logistic Regression: reduce C (inverse of regularization)
    if mt == "logistic":
        C = getattr(model, "C", 1.0)
        model.set_params(C=C / (1 + reg_strength * 2))
    
    # Tree-based models
    elif mt in {"random_forest", "extra_trees", "gradient_boosting"}:
        max_depth = getattr(model, "max_depth", 8)
        min_samples_leaf = getattr(model, "min_samples_leaf", 15)
        new_max_depth = max(2, int(max_depth / (1 + reg_strength * 0.5)))
        new_min_samples = min(int(min_samples_leaf * (1 + reg_strength * 0.5)), 50)
        model.set_params(max_depth=new_max_depth, min_samples_leaf=new_min_samples)
    
    # XGBoost
    elif mt == "xgboost":
        reg_alpha = getattr(model, "reg_alpha", 0.5)
        reg_lambda = getattr(model, "reg_lambda", 2.0)
        model.set_params(
            reg_alpha=reg_alpha * reg_strength,
            reg_lambda=reg_lambda * reg_strength,
        )
    
    # LightGBM
    elif mt == "lgbm":
        reg_alpha = getattr(model, "reg_alpha", 0.5)
        reg_lambda = getattr(model, "reg_lambda", 2.0)
        model.set_params(
            reg_alpha=reg_alpha * reg_strength,
            reg_lambda=reg_lambda * reg_strength,
        )
    
    # SVC: reduce C parameter
    elif mt in {"svm", "svc"}:
        C = getattr(model, "C", 1.0)
        model.set_params(C=C / (1 + reg_strength * 2))
    
    # MLP: increase alpha (L2 regularization)
    elif mt == "mlp":
        alpha = getattr(model, "alpha", 0.0001)
        model.set_params(alpha=alpha * (1 + reg_strength * 10))
    
    # KNN: increase n_neighbors
    elif mt == "knn":
        n_neighbors = getattr(model, "n_neighbors", 5)
        new_neighbors = min(int(n_neighbors * (1 + reg_strength * 0.5)), 30)
        model.set_params(n_neighbors=new_neighbors)
    
    return model


def _get_regression_param_grid(model_type: str) -> Dict[str, list]:
    """Return parameter grid for regression model tuning.

    Returns empty dict if no tuning parameters defined for model type.

    Args:
        model_type (str): Type of regression model

    Returns:
        Dict[str, list]: Parameter grid for GridSearchCV

    Supported models:
        - xgboost: n_estimators, max_depth, learning_rate, subsample, colsample_bytree, reg_lambda
        - lgbm: n_estimators, max_depth, learning_rate, num_leaves, reg_lambda
        - catboost: n_estimators, max_depth, learning_rate, l2_leaf_reg
        - random_forest: n_estimators, max_depth, min_samples_leaf, max_features
        - extra_trees: n_estimators, max_depth, min_samples_leaf, max_features
        - gradient_boosting: n_estimators, max_depth, learning_rate, subsample
        - decision_tree: max_depth, min_samples_leaf, criterion
        - hist_gradient_boosting: max_iter, max_depth, learning_rate, l2_regularization
        - svr: C, kernel, gamma, epsilon
        - lasso: alpha
        - elasticnet: alpha, l1_ratio
        - ridge: alpha
        - huber: epsilon, alpha
        - knn: n_neighbors, weights, metric
        - mlp: hidden_layer_sizes, alpha, learning_rate, activation

    Example:
        >>> grid = _get_regression_param_grid('xgboost')
        >>> print(grid)
        {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.7, 0.9],
            'colsample_bytree': [0.6, 0.8]
        }
    """
    mt = model_type.lower()

    # ===================================================================
    # Gradient Boosting Models - High Variance, Strong Regularization
    # ===================================================================
    if mt == "xgboost":
        return {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.6, 0.8],
            "reg_lambda": [0.5, 1.0, 2.0],
            "reg_alpha": [0.0, 0.1, 0.5],
        }
    
    if mt == "lgbm":
        return {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "num_leaves": [15, 31, 63],
            "reg_lambda": [0.5, 1.0, 2.0],
            "reg_alpha": [0.0, 0.1, 0.5],
            "min_child_samples": [20, 40],
        }
    
    if mt == "catboost":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
            "subsample": [0.7, 0.9],
        }
    
    if mt == "gradient_boosting":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9],
            "min_samples_leaf": [20, 40],
            "min_samples_split": [40, 60],
        }
    
    if mt == "hist_gradient_boosting":
        return {
            "max_iter": [50, 100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "l2_regularization": [0.5, 1.0, 2.0, 5.0],
            "max_bins": [64, 128, 255],
        }
    
    # ===================================================================
    # Tree Ensemble Models (Random Forest, Extra Trees)
    # ===================================================================
    if mt == "random_forest":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_leaf": [10, 20, 40],
            "min_samples_split": [20, 40, 60],
            "max_features": [0.3, 0.5, 0.7, "sqrt", "log2"],
        }
    
    if mt == "extra_trees":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_leaf": [10, 20, 40],
            "min_samples_split": [20, 40, 60],
            "max_features": [0.3, 0.5, 0.7, "sqrt", "log2"],
        }
    
    if mt == "decision_tree":
        return {
            "max_depth": [3, 5, 7, 10, 15],
            "min_samples_leaf": [5, 10, 20, 40],
            "min_samples_split": [10, 20, 40],
            "criterion": ["squared_error", "absolute_error", "friedman_mse"],
            "splitter": ["best", "random"],
        }
    
    # ===================================================================
    # Kernel & Distance-based Models
    # ===================================================================
    if mt == "svr":
        return {
            "C": [0.01, 0.1, 1, 10, 100],
            "kernel": ["rbf", "linear", "poly"],
            "gamma": ["scale", "auto"],
            "epsilon": [0.01, 0.1, 0.2],
            "degree": [2, 3],  # for poly kernel
        }
    
    if mt == "knn":
        return {
            "n_neighbors": [3, 5, 7, 9, 15, 20],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan", "minkowski"],
        }
    
    # ===================================================================
    # Linear & Regularized Models (Anti-Overfitting)
    # ===================================================================
    if mt == "ridge":
        return {
            "alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        }
    
    if mt == "lasso":
        return {
            "alpha": [0.0001, 0.001, 0.01, 0.1, 1.0],
            "max_iter": [5000, 10000],
            "selection": ["cyclic", "random"],
        }
    
    if mt == "elasticnet":
        return {
            "alpha": [0.0001, 0.001, 0.01, 0.1],
            "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
            "max_iter": [5000, 10000],
        }
    
    if mt == "huber":
        return {
            "epsilon": [1.15, 1.35, 1.5, 2.0],
            "alpha": [0.0001, 0.001, 0.01, 0.1],
            "max_iter": [500, 1000, 2000],
        }
    
    # ===================================================================
    # Neural Networks
    # ===================================================================
    if mt == "mlp":
        return {
            "hidden_layer_sizes": [(50,), (100,), (64, 32), (100, 50), (128, 64)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate": ["constant", "adaptive"],
            "learning_rate_init": [0.001, 0.01],
            "max_iter": [500, 1000, 2000],
        }
    
    # Default: no tuning parameters
    return {}


def _get_classification_param_grid(model_type: str) -> Dict[str, list]:
    """Return parameter grid for classification model tuning.

    Returns empty dict if no tuning parameters defined for model type.
    
    Args:
        model_type (str): Type of classification model
        
    Returns:
        Dict[str, list]: Parameter grid for GridSearchCV

    Supported models:
        - xgboost: n_estimators, max_depth, learning_rate, subsample, colsample_bytree, reg_lambda
        - lgbm: n_estimators, max_depth, learning_rate, num_leaves, reg_lambda
        - catboost: n_estimators, max_depth, learning_rate, l2_leaf_reg
        - random_forest: n_estimators, max_depth, min_samples_leaf, max_features
        - extra_trees: n_estimators, max_depth, min_samples_leaf, max_features
        - gradient_boosting: n_estimators, max_depth, learning_rate, subsample
        - decision_tree: max_depth, min_samples_leaf, criterion, splitter
        - logistic: C, penalty, solver
        - svc: C, kernel, gamma
        - mlp: hidden_layer_sizes, alpha, learning_rate, activation
        - lda: shrinkage, solver
        - qda: reg_param

    Example:
        >>> grid = _get_classification_param_grid('xgboost')
        >>> print(grid)
        {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.7, 0.9],
            'colsample_bytree': [0.6, 0.8],
            'reg_lambda': [0.5, 2.0]
        }
    """
    mt = model_type.lower()

    # ===================================================================
    # Gradient Boosting Models - High Variance, Strong Regularization
    # ===================================================================
    if mt == "xgboost":
        return {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.6, 0.8],
            "reg_lambda": [0.5, 1.0, 2.0],
            "reg_alpha": [0.0, 0.1, 0.5],
        }
    
    if mt == "lgbm":
        return {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "num_leaves": [15, 31, 63],
            "reg_lambda": [0.5, 1.0, 2.0],
            "reg_alpha": [0.0, 0.1, 0.5],
            "min_child_samples": [20, 40],
        }
    
    if mt == "catboost":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
            "subsample": [0.7, 0.9],
        }
    
    if mt == "gradient_boosting":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9],
            "min_samples_leaf": [20, 40],
            "min_samples_split": [40, 60],
        }
    
    # ===================================================================
    # Tree Ensemble Models (Random Forest, Extra Trees)
    # ===================================================================
    if mt == "random_forest":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_leaf": [10, 20, 40],
            "min_samples_split": [20, 40, 60],
            "max_features": [0.3, 0.5, 0.7, "sqrt", "log2"],
        }
    
    if mt == "extra_trees":
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_leaf": [10, 20, 40],
            "min_samples_split": [20, 40, 60],
            "max_features": [0.3, 0.5, 0.7, "sqrt", "log2"],
        }
    
    if mt == "decision_tree":
        return {
            "max_depth": [3, 5, 7, 10, 15],
            "min_samples_leaf": [5, 10, 20, 40],
            "min_samples_split": [10, 20, 40],
            "criterion": ["gini", "entropy"],
            "splitter": ["best", "random"],
        }
    
    # ===================================================================
    # Linear & Regularized Models
    # ===================================================================
    if mt == "logistic":
        return {
            "C": [0.01, 0.1, 1, 10, 100],
            "penalty": ["l1", "l2"],
            "solver": ["liblinear", "saga"],
            "max_iter": [1000, 5000],
        }
    
    if mt in {"svm", "svc"}:
        return {
            "C": [0.01, 0.1, 1, 10, 100],
            "kernel": ["rbf", "linear", "poly"],
            "gamma": ["scale", "auto"],
            "degree": [2, 3],  # for poly kernel
        }
    
    # ===================================================================
    # Neural Networks
    # ===================================================================
    if mt == "mlp":
        return {
            "hidden_layer_sizes": [(50,), (100,), (64, 32), (100, 50)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate": ["constant", "adaptive"],
            "learning_rate_init": [0.001, 0.01],
            "max_iter": [500, 1000, 2000],
        }
    
    # ===================================================================
    # Probabilistic & Discriminant Models (Limited tuning)
    # ===================================================================
    if mt == "naive_bayes":
        # GaussianNB has no hyperparameters to tune
        return {}
    
    if mt == "lda":
        return {
            "shrinkage": [None, "auto", 0.1, 0.5],
            "solver": ["svd", "lsqr", "eigen"],
        }
    
    if mt == "qda":
        return {
            "reg_param": [0.0, 0.001, 0.01, 0.1],
        }
    
    if mt == "knn":
        return {
            "n_neighbors": [3, 5, 7, 9, 15, 20],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan", "minkowski"],
        }
    
    # Default: no tuning parameters
    return {}


def _extract_cv_params(cv_obj: Any) -> Dict[str, Any]:
    """
    Extract parameters from a cross-validation splitter object safely.
    
    Works with KFold, StratifiedKFold, StratifiedShuffleSplit, etc.
    Falls back to object attributes if get_params() is not available.
    
    Args:
        cv_obj: Cross-validator object from sklearn.model_selection
    
    Returns:
        Dict with CV parameters
    """
    # Try get_params() first (for Pipeline and similar objects)
    if hasattr(cv_obj, "get_params") and callable(cv_obj.get_params):
        try:
            return cv_obj.get_params()
        except (AttributeError, TypeError):
            pass
    
    # Fallback: extract common CV attributes
    cv_params = {}
    
    # Standard attributes for KFold, StratifiedKFold, etc.
    for attr in ["n_splits", "shuffle", "random_state", "test_size", "train_size"]:
        if hasattr(cv_obj, attr):
            cv_params[attr] = getattr(cv_obj, attr)
    
    # Add type info if no params found
    if not cv_params:
        cv_params["type"] = type(cv_obj).__name__
    
    return cv_params


def _validated_groups(X, groups, y=None):
    """Return positional group labels, rejecting silently misaligned inputs."""
    if groups is None:
        return None
    if isinstance(X, pd.DataFrame) and isinstance(groups, pd.Series):
        if not X.index.equals(groups.index):
            raise ValueError("groups and X must have identical indexes and order")
    if isinstance(X, pd.DataFrame) and isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("y and X must have identical indexes when groups is provided")
    values = np.asarray(groups)
    if values.ndim != 1 or len(values) != len(X):
        raise ValueError("groups must be one-dimensional and aligned with X")
    if pd.isna(values).any():
        raise ValueError("groups must not contain missing values")
    return values


def _group_cv(cv, *, classification=False, random_state=42, shuffle=True,
              repeats=1):
    """Grouped CV for the optional groups= path (sklearn >= 1.4)."""
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    if repeats != 1:
        raise ValueError("Grouped CV requires cv_repeats=1")
    if isinstance(cv, (int, np.integer)):
        if classification:
            return StratifiedGroupKFold(
                n_splits=cv, shuffle=shuffle,
                random_state=random_state if shuffle else None,
            )
        return GroupKFold(n_splits=cv)
    if not isinstance(cv, (GroupKFold, StratifiedGroupKFold)):
        raise ValueError("With groups, cv must be an integer, GroupKFold or StratifiedGroupKFold")
    return cv


def _group_folds(cv, X, y, groups):
    """Materialize and explicitly audit group-disjoint folds."""
    folds = list(cv.split(X, y, groups))
    if not folds:
        raise ValueError("No validation folds generated")
    for train, valid in folds:
        if set(groups[train]).intersection(groups[valid]):
            raise ValueError("CV split contains overlapping groups")
    return folds


def _make_regressor(model_type: str, random_state: int, n_jobs: int, regularization_strength: float | None = None):
    """
    Create a bare regressor. No scaling, no pipeline, no tuning.
    Models incluidos: árboles, boosting, lineales, kernel y vecinos.
    
    Args:
        model_type: Type of regressor
        random_state: Random seed
        n_jobs: Parallel jobs
        regularization_strength: Optional regularization multiplier (0.1-10.0).
                                 If provided, applies additional regularization to improve CV.
    """

    mt = model_type.lower()

    # --------------------------------------------------
    # Boosting
    # --------------------------------------------------
    if mt == "xgboost":
        from xgboost import XGBRegressor

        model = XGBRegressor(
            n_estimators=1200,
            learning_rate=0.02,        # más lento
            max_depth=3,               # árboles más simples
            min_child_weight=5,        # más restricción
            subsample=0.7,
            colsample_bytree=0.6,
            reg_alpha=0.5,             # L1 → sparsity (útil en QSAR)
            reg_lambda=2.0,            # L2 fuerte
            gamma=0.1,                 # poda leve
            tree_method="hist",
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "lgbm":
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(
            n_estimators=1500,
            learning_rate=0.02,
            max_depth=6,               # límite explícito
            num_leaves=15,             # árbol chico → generaliza mejor
            min_child_samples=40,      # más conservador
            subsample=0.7,
            colsample_bytree=0.6,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_iter=1200,
            learning_rate=0.02,
            max_depth=3,               # árboles chicos
            min_samples_leaf=40,       # fuerte restricción
            l2_regularization=2.0,
            max_bins=128,              # menos granularidad
            early_stopping=True,
            n_iter_no_change=40,
            validation_fraction=0.15,
            random_state=random_state,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)
    
    if mt == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingRegressor

        model = GradientBoostingRegressor(
            n_estimators=1200,
            learning_rate=0.02,
            max_depth=3,               # árboles chicos
            min_samples_leaf=40,       # fuerte restricción
            subsample=0.7,
            max_features=0.6,
            random_state=random_state,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    # --------------------------------------------------
    # Árboles / ensembles
    # --------------------------------------------------
    if mt == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=800,
            max_depth=8,               # árboles más chicos
            min_samples_leaf=15,       # fuerte restricción
            min_samples_split=20,
            max_features=0.5,          # más aleatoriedad
            bootstrap=True,
            oob_score=True,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor

        model = ExtraTreesRegressor(
            n_estimators=800,
            max_depth=8,               # árboles chicos
            min_samples_leaf=15,       # fuerte restricción
            min_samples_split=20,
            max_features=0.5,
            bootstrap=False,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    # --------------------------------------------------
    # Lineales / regularizados (anti-overfitting)
    # --------------------------------------------------
    if mt == "linear":
        # OLS reemplazado por Ridge → baseline estable
        from sklearn.linear_model import Ridge

        model = Ridge(
            alpha=1.0,              # subir a 5–10 si p >> n
            random_state=random_state,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "ridge":
        from sklearn.linear_model import Ridge

        model = Ridge(
            alpha=2.0,              # más conservador que default
            random_state=random_state,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "lasso":
        from sklearn.linear_model import Lasso

        model = Lasso(
            alpha=0.05,             # evita selección excesiva por ruido
            max_iter=100_000,
            selection="random",     # más estable en alta colinealidad
            random_state=random_state,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "elasticnet":
        from sklearn.linear_model import ElasticNet

        model = ElasticNet(
            alpha=0.1,              # regularización total
            l1_ratio=0.5,           # balance sparsity / estabilidad
            max_iter=100_000,
            random_state=random_state,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "huber":
        from sklearn.linear_model import HuberRegressor

        model = HuberRegressor(
            epsilon=1.35,           # robustez a outliers
            alpha=0.01,             # agrega regularización (default es débil)
            max_iter=1_000,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)
    # --------------------------------------------------
    # Kernel / vecinos
    # --------------------------------------------------
    if mt == "svr":
        from sklearn.svm import SVR

        model = SVR(
            kernel="rbf",
            C=1.0,                  # bajar C → menos overfitting
            epsilon=0.1,
            gamma="scale",          # evita tuning manual riesgoso
            cache_size=2000,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    if mt == "knn":
        from sklearn.neighbors import KNeighborsRegressor

        model = KNeighborsRegressor(
            n_neighbors=15,         # más vecinos → suaviza
            weights="distance",     # reduce impacto de vecinos lejanos
            metric="minkowski",
            p=2,
            n_jobs=n_jobs,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)

    # --------------------------------------------------
    # Redes neuronales simples (regularizadas)
    # --------------------------------------------------
    if mt == "mlp":
        from sklearn.neural_network import MLPRegressor

        model = MLPRegressor(
            hidden_layer_sizes=(64, 32),  # chico, evita memorizar
            activation="relu",
            solver="adam",
            alpha=0.001,                 # L2 fuerte
            learning_rate_init=0.001,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            max_iter=2000,
            random_state=random_state,
        )
        return _apply_regularization_to_regressor(model, model_type, regularization_strength)
    
    raise ValueError(f"Unknown regressor: {model_type}")



def _make_classifier(model_type: str, random_state: int, n_jobs: int, regularization_strength: float | None = None):
    """
    Factory function for creating bare sklearn-compatible classifiers.
    Automatically supports most common QSAR classification algorithms.

    Args:
        model_type (str): Model type name (case-insensitive)
        random_state (int): Random seed
        n_jobs (int): Parallel jobs
        regularization_strength (float | None): Optional regularization multiplier (0.1-10.0).
                                               If provided, applies additional regularization to improve CV.

    Returns:
        Instantiated classifier
    """
    mt = model_type.lower()

    # --- Gradient Boosting / Tree-based ---
    if mt == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
            eval_metric="logloss",
            use_label_encoder=False,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "lgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            random_state=random_state,
            verbose=0,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=800,
            max_depth=8,
            min_samples_leaf=15,
            min_samples_split=20,
            max_features=0.5,
            bootstrap=True,
            random_state=random_state,
            n_jobs=n_jobs,
            class_weight=None,  # Will be set by _calculate_imbalance_params if needed
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier
        model = ExtraTreesClassifier(
            n_estimators=800,
            max_depth=8,
            min_samples_leaf=15,
            min_samples_split=20,
            max_features=0.5,
            bootstrap=False,
            random_state=random_state,
            n_jobs=n_jobs,
            class_weight=None,  # Will be set by _calculate_imbalance_params if needed
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(
            n_estimators=800,
            learning_rate=0.02,
            max_depth=3,
            min_samples_leaf=40,
            subsample=0.7,
            max_features=0.6,
            random_state=random_state,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier
        model = DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=15,
            min_samples_split=20,
            random_state=random_state,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=5,
            learning_rate=0.1,
            l2_regularization=2.0,
            max_bins=255,
            random_state=random_state,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    # --- Linear / Kernel models ---
    elif mt == "logistic":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(
            random_state=random_state,
            max_iter=5000,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt in {"svm", "svc"}:
        from sklearn.svm import SVC
        model = SVC(
            probability=True,
            cache_size=2000,
            random_state=random_state,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        model = KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=n_jobs,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "mlp":
        from sklearn.neural_network import MLPClassifier
        model = MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=1000,
            random_state=random_state,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    # --- Probabilistic / Discriminant ---
    elif mt == "naive_bayes":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB()

    elif mt == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis()

    elif mt == "qda":
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        return QuadraticDiscriminantAnalysis(reg_param=0.01)

    # --- Ridge / Lasso / ElasticNet (as classifiers) ---
    elif mt == "ridge":
        from sklearn.linear_model import RidgeClassifier
        model = RidgeClassifier(
            alpha=1.0,
            random_state=random_state,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "lasso":
        # Lasso doesn't have a classifier variant; use LogisticRegression with L1
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(
            penalty="l1",
            solver="saga",
            C=1.0,
            max_iter=5000,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    elif mt == "elasticnet":
        # ElasticNet doesn't have a classifier variant; use SGDClassifier with elasticnet
        from sklearn.linear_model import SGDClassifier
        model = SGDClassifier(
            loss="log_loss",  # logistic regression
            penalty="elasticnet",
            alpha=0.0001,
            l1_ratio=0.5,
            max_iter=1000,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return _apply_regularization_to_classifier(model, model_type, regularization_strength)

    else:
        raise ValueError(f"Unknown classifier: {model_type}")



def _calculate_imbalance_params(
    y_fit: np.ndarray,
    model_type: str,
    balance_classes: bool = True,
) -> tuple[dict, str]:
    """
    Calculate model-specific parameters to handle class imbalance.
    
    Returns:
        Tuple of (params_dict, info_string) where:
        - params_dict: parameters to apply via set_params()
        - info_string: human-readable description of what will be applied
    """
    params = {}
    info = ""
    
    if not balance_classes:
        return params, "No class balancing"
    
    unique_classes, counts = np.unique(y_fit, return_counts=True)
    n_classes = len(unique_classes)
    imbalance_ratio = counts.max() / (counts.min() + 1e-10)
    
    mt = model_type.lower()
    
    # XGBoost: use scale_pos_weight for binary classification
    if mt == "xgboost" and n_classes == 2:
        # scale_pos_weight = count_of_negatives / count_of_positives
        scale_pos_weight = counts[0] / (counts[1] + 1e-10)
        params["scale_pos_weight"] = float(scale_pos_weight)
        info = f"XGBoost (binary): scale_pos_weight={scale_pos_weight:.2f} (ratio {imbalance_ratio:.1f}:1)"
    elif mt == "xgboost" and n_classes > 2:
        # For multiclass, XGBoost doesn't have scale_pos_weight
        info = f"XGBoost (multiclass {n_classes} classes): No scale_pos_weight (ratio {imbalance_ratio:.1f}:1)"
    
    # LightGBM: use is_unbalance=True for automatic handling
    elif mt == "lgbm":
        params["is_unbalance"] = True
        info = f"LightGBM: is_unbalance=True (ratio {imbalance_ratio:.1f}:1)"
    
    # RandomForest/ExtraTree: use balanced_subsample for better handling
    elif mt in {"random_forest", "extra_trees"}:
        params["class_weight"] = "balanced_subsample"
        info = f"{mt.replace('_', ' ').title()}: class_weight='balanced_subsample' (ratio {imbalance_ratio:.1f}:1)"
    
    # GradientBoosting: use min_samples_leaf to favor minority class
    elif mt == "gradient_boosting":
        info = f"GradientBoosting: No native imbalance param (ratio {imbalance_ratio:.1f}:1)"
    
    # LogisticRegression, SVC: set class_weight='balanced'
    elif mt in {"logistic", "svc", "svm"}:
        params["class_weight"] = "balanced"
        info = f"{mt.title()}: class_weight='balanced' (ratio {imbalance_ratio:.1f}:1)"
    
    # Default: try class_weight='balanced' if supported
    else:
        # Will be set if hasattr check passes
        info = f"{mt.title()}: Attempting class_weight='balanced' (ratio {imbalance_ratio:.1f}:1)"
    
    return params, info


def _needs_scaling_regression(model_type: str) -> bool:
    """Linear and kernel models need scaling, trees don't."""
    return model_type.lower() in {"svr", "lasso", "elasticnet"}


def _needs_scaling_classification(model_type: str) -> bool:
    """Same idea as regression."""
    return model_type.lower() in {"logistic", "svc", "ridge", "lasso", "elasticnet"}


def _supports_classification_rfe(model_type: str) -> bool:
    """
    Check if a classifier model supports RFE natively (has feature_importances_ or coef_).
    
    Models that DON'T support RFE out-of-the-box:
    - svc/svm: No feature_importances_ (would need permutation_importance)
    - knn: No feature_importances_ (neighbor-based, no feature attribution)
    - mlp: Has coef_ but RFE sometimes fails with it
    - naive_bayes: No feature_importances_ (probabilistic)
    
    Returns:
        bool: True if model supports RFE, False otherwise
    """
    mt = model_type.lower()
    unsupported_for_rfe = {
        "svc", "svm", "knn", "mlp", "naive_bayes",
    }
    return mt not in unsupported_for_rfe


def _select_scaler(X: pd.DataFrame):
    """Pick a scaler based on how ugly the distributions look."""
    avg_kurt = X.kurt(numeric_only=True).mean()
    # heavy tails -> robust, otherwise standard
    return RobustScaler() if avg_kurt > 3 else StandardScaler()


def _make_target_transformer(method: str | None, y: pd.Series):
    """
    Build a target transformer. Kept explicit on purpose.
    Args:
        method (str | None): Transformation method
        y (pd.Series): Target variable
    Returns:
        Transformer object or None
        Example:
            >>> transformer = _make_target_transformer('yeojohnson', y)
            >>> print(transformer)
            PowerTransformer(method='yeo-johnson', standardize=True)
    """
    from sklearn.preprocessing import (
        PowerTransformer,
        QuantileTransformer,
        FunctionTransformer,
    )

    if method is None:
        return None

    if method == "yeojohnson":
        return PowerTransformer(method="yeo-johnson")

    if method == "quantile_normal":
        return QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(len(y), 500),
        )

    if method == "log1p":
        return FunctionTransformer(np.log1p, np.expm1)

    if method == "sqrt":
        return FunctionTransformer(np.sqrt, lambda x: x**2)

    raise ValueError(f"Unknown target transform: {method}")


def detect_gpu_support(model_type: str, verbose: bool = True) -> bool:
    """
    Check if a given QSAR/QSPR model type supports GPU acceleration in this environment.

    Supports: xgboost, lgbm, catboost, hgb, mlp, gboost, random_forest, svr, knn, elasticnet, lasso.
    
    Args:
        model_type (str): Type of the model to check for GPU support.
        verbose (bool): Whether to print detailed information about GPU detection.

    Returns:
        bool: True if GPU support is detected, False otherwise.

    Example:
        >>> detect_gpu_support('xgboost')
        Model type: xgboost
        GPU supported: Yes
        Details: XGBoost GPU backend available (1 device(s))
        True

    """
    model_type = model_type.lower()
    has_gpu = False
    reason = ""

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        cuda_version = torch.version.cuda
        gpu_count = torch.cuda.device_count()
        print(f"Detected {gpu_count} CUDA device(s), CUDA version: {cuda_version}")
    except Exception:
        cuda_available = False

    # ==========================================================
    # XGBoost
    # ==========================================================
    if model_type == "xgboost":
        try:
            import xgboost as xgb

            devices = xgb.rabit.get_num_visible_devices()
            if devices > 0:
                has_gpu = True
                reason = f"XGBoost GPU backend available ({devices} device(s))"
            elif cuda_available:
                has_gpu = True
                reason = "CUDA available; can use tree_method='gpu_hist'"
        except Exception as e:
            reason = f"No GPU backend detected for XGBoost ({e})"

    # ==========================================================
    # LightGBM
    # ==========================================================
    elif model_type == "lgbm":
        try:
            import lightgbm as lgb

            has_gpu = lgb.basic._LIB.LGBM_BoosterGetDevice is not None
            if has_gpu:
                reason = "LightGBM compiled with GPU support"
            else:
                reason = "LightGBM installed without GPU backend"
        except Exception as e:
            reason = f"LightGBM GPU check failed: {e}"

    # ==========================================================
    # CatBoost
    # ==========================================================
    elif model_type == "catboost":
        try:
            import catboost

            has_gpu = "GPU" in catboost.config.get_catboost_bin_type()
            reason = (
                "CatBoost GPU backend detected"
                if has_gpu
                else "CPU-only build of CatBoost"
            )
        except Exception as e:
            reason = f"CatBoost GPU check failed: {e}"

    # ==========================================================
    # Neural networks / MLP
    # ==========================================================
    elif model_type in ["mlp"]:
        has_gpu = cuda_available
        reason = (
            "PyTorch CUDA backend available"
            if cuda_available
            else "PyTorch running on CPU"
        )

    # ==========================================================
    # Scikit-learn models (RF, SVR, ElasticNet, etc.)
    # ==========================================================
    elif model_type in [
        "random_forest",
        "extratrees",
        "svr",
        "knn",
        "lasso",
        "elasticnet",
        "gboost",
        "hgb",
        "gpr",
    ]:
        has_gpu = False
        reason = "Scikit-learn algorithms are CPU-only (no GPU backend)"

    else:
        reason = "Unknown model type or unsupported for GPU detection"

    if verbose:
        print(f"Model type: {model_type}")
        print(f"GPU supported: {'Yes' if has_gpu else 'No'}")
        print(f"Details: {reason}")

        # Optional: check hardware visibility
        try:
            subprocess.run(
                ["nvidia-smi"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
        except Exception:
            print(
                "⚠️  No NVIDIA driver or GPU detected by system (nvidia-smi not found)."
            )

    return has_gpu


def estimate_grid_size(param_grid: dict, cv: int = 5, n_jobs: int = 1) -> None:
    """
    Estimate the total number of model fits for a given param grid and CV.
    Prints total combinations, total CV fits, and rough computational cost.

    Args:
        param_grid (dict): parameter grid as used in GridSearchCV
        cv (int): number of CV folds
        n_jobs (int): parallel jobs (for estimation)

    Returns:
        None

    Example:
        >>> param_grid = {'alpha': [0.1, 0.01], 'l1_ratio': [0.5, 0.7]}
        >>> estimate_grid_size(param_grid, cv=3, n_jobs=2)
        Grid Size Estimation
        Total combinations:         4
        CV folds:                   3
        Total model fits:           12
        Parallel jobs (n_jobs):     2
        Effective serial fits:      6
        Expected time grows linearly with total_cv_fits.
        You can use mode='minimal' or RandomizedSearchCV for faster tuning.
    """
    total_combinations = 1
    for k, v in param_grid.items():
        if isinstance(v, (list, tuple, np.ndarray)):
            total_combinations *= len(v)
        else:
            total_combinations *= 1

    total_cv_fits = total_combinations * cv
    effective_jobs = max(1, n_jobs)

    print("Grid Size Estimation")
    print(f"{'Total combinations:':25s} {total_combinations:,}")
    print(f"{'CV folds:':25s} {cv}")
    print(f"{'Total model fits:':25s} {total_cv_fits:,}")
    print(f"{'Parallel jobs (n_jobs):':25s} {effective_jobs}")
    print(f"{'Effective serial fits:':25s} {int(total_cv_fits / effective_jobs):,}")
    print("Expected time grows linearly with total_cv_fits.")
    print("You can use mode='minimal' or RandomizedSearchCV for faster tuning.")



def _apply_regression_rfe(
    Xc: pd.DataFrame,
    yc: pd.Series,
    *,
    rfe_estimator: str,
    rfe_step: float,
    rfe_min_features: int | None,
    max_features_cap: int | None,
    random_state: int,
    manage_nan: str = "median",
) -> tuple[pd.DataFrame, list[str], int, int, int]:

    from sklearn.feature_selection import RFE
    from sklearn.linear_model import Lasso, ElasticNet
    from sklearn.utils import resample
    import numpy as np

    # --- NaN handling ---
    if manage_nan == "median":
        Xc = Xc.fillna(Xc.median())
    elif manage_nan == "mean":
        Xc = Xc.fillna(Xc.mean())
    else:
        Xc = Xc.dropna()

    n_total = Xc.shape[1]

    # --- estimators QSAR ---
    def _rf():
        from sklearn.ensemble import RandomForestRegressor
        max_depth = int(np.log2(n_total)) + 1 if n_total > 0 else None
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=max_depth,
            n_jobs=-1,
            random_state=random_state,
        )

    def _gbr():
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(random_state=random_state)

    estimators = {
        "lasso": lambda: Lasso(alpha=0.01, random_state=random_state, max_iter=10_000, selection="random"),
        "elasticnet": lambda: ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=random_state, max_iter=10_000),
        "rf": _rf,
        "gbr": _gbr,
        "stability_lasso": lambda: Lasso(alpha=0.01, random_state=random_state, max_iter=10_000, selection="random"),
    }

    if rfe_estimator not in estimators:
        raise ValueError("invalid rfe_estimator")

    rfe_base = estimators[rfe_estimator]()

    # --- bounds ---
    min_features = rfe_min_features if rfe_min_features is not None else 10
    max_features = max_features_cap if max_features_cap is not None else n_total

    if min_features > max_features:
        raise ValueError("min_features > max_features")

    target_n = int(n_total * 0.3)
    target_n = max(min_features, min(max_features, target_n))

    def _run_rfe(X, y):
        selector = RFE(
            estimator=rfe_base,
            step=rfe_step,
            n_features_to_select=target_n,
        )
        selector.fit(X, y)
        return selector.support_

    # ============================================================
    if rfe_estimator != "stability_lasso":
        support = _run_rfe(Xc, yc)
    else:
        n_boot = 30
        counts = np.zeros(n_total, dtype=float)

        for i in range(n_boot):
            Xb, yb = resample(Xc, yc, replace=True, random_state=random_state + i)
            counts += _run_rfe(Xb, yb).astype(float)

        freq = counts / n_boot
        support = freq >= 0.6

        if support.sum() < min_features:
            idx = np.argsort(freq)[::-1][:target_n]
            support = np.zeros_like(freq, dtype=bool)
            support[idx] = True
    # ============================================================

    n_selected = support.sum()

    if n_selected < min_features or n_selected > max_features:
        raise RuntimeError(
            f"RFE selected {n_selected} features "
            f"(outside [{min_features}, {max_features}])"
        )

    selected_features = Xc.columns[support].tolist()
    Xc = Xc[selected_features]

    return Xc, selected_features, min_features, max_features, target_n


def _apply_classification_rfe(
    Xc: pd.DataFrame,
    y_fit: np.ndarray,
    *,
    estimator: Any,
    rfe_step: float,
    rfe_min_features: int | None = None,
    max_features_cap: int | None = None,
    random_state: int = 42,
    use_stability: bool = False,
    manage_nan: str = "median",
) -> tuple[pd.DataFrame, list[str], int, int, int]:
    """
    Apply external RFE for classification with optional stability and bounds.
    Returns: (Xc_selected, feature_names, min_features, max_features, target_n)
    """
    from sklearn.feature_selection import RFE
    from sklearn.utils import resample
    import numpy as np

    # --- NaN handling ---
    if manage_nan == "median":
        Xc = Xc.fillna(Xc.median())
    elif manage_nan == "mean":
        Xc = Xc.fillna(Xc.mean())
    else:
        Xc = Xc.dropna()

    n_total = Xc.shape[1]

    # --- bounds ---
    min_features = rfe_min_features if rfe_min_features is not None else 10
    max_features = max_features_cap if max_features_cap is not None else n_total

    if min_features > max_features:
        raise ValueError("min_features > max_features")

    target_n = int(n_total * 0.3)
    target_n = max(min_features, min(max_features, target_n))

    def _run_rfe(X, y):
        selector = RFE(estimator=estimator, step=rfe_step, n_features_to_select=target_n)
        selector.fit(X, y)
        return selector.support_

    # --- stability: optional bootstrap ---
    if not use_stability:
        support = _run_rfe(Xc, y_fit)
    else:
        n_boot = 30
        counts = np.zeros(n_total, dtype=float)
        for i in range(n_boot):
            Xb, yb = resample(Xc, y_fit, replace=True, random_state=random_state + i)
            counts += _run_rfe(Xb, yb).astype(float)
        freq = counts / n_boot
        support = freq >= 0.6
        if support.sum() < min_features:
            idx = np.argsort(freq)[::-1][:target_n]
            support = np.zeros_like(freq, dtype=bool)
            support[idx] = True

    n_selected = support.sum()

    if n_selected < min_features or n_selected > max_features:
        raise RuntimeError(
            f"RFE selected {n_selected} features "
            f"(outside [{min_features}, {max_features}])"
        )

    selected_features = Xc.columns[support].tolist()
    Xc = Xc[selected_features]

    return Xc, selected_features, min_features, max_features, target_n

def train_qsar_regression(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "random_forest",  # xgboost | lgbm | random_forest | svr | lasso | elasticnet
    # --- generalización ---
    cv: int = 5,
    cv_repeats: int = 1,  # >1 activa RepeatedKFold
    scoring: str | dict = "neg_mean_absolute_error",
    refit_metric: str | None = None,
    random_state: int = 42,
    # --- regularización / capacidad ---
    early_stopping_rounds: int | None = None,  # solo boosting
    validation_fraction: float = 0.2,  # para early stopping
    regularization_strength: float | None = None,  # opcional: multiplier para regularización (mejora CV)
    max_features_cap: int | None = None,  # hard cap post-RFE
    # --- feature selection ---
    run_rfe: bool = False,
    rfe_estimator: str | None = None,  # "lasso" | "elasticnet" | None
    rfe_step: float = 0.1,
    rfe_min_features: int | None = None,
    # manage NaNs in features: VarianceThreshold + model-specific handling (e.g. XGBoost puede manejar NaNs)
    impute_nan: str = None,  # "mean", "median", or None
    # --- target ---
    target_transform: str | object | None = None,  # string, sklearn transformer, or "auto"
    # --- tuning ---
    tune: bool = True,
    search: str = "random",  # grid | random | none
    n_iter: int = 30,  # random search
    n_jobs: int = -1,
    # --- extensibilidad ---
    estimator_kwargs: dict | None = None,
    search_kwargs: dict | None = None,
    groups=None,
):
    """
    Wrapper único para regresión QSAR.
    RFE externo (estable), pipeline simple y target transform opcional o automático.

    groups: optional aligned chemical group labels; uses GroupKFold for integer cv.
    Grouped tuning requires cv_repeats=1 and no early stopping.

    - target_transform puede ser:
        * None → sin transformación
        * str  → 'yeojohnson', 'log1p', etc.
        * sklearn Transformer (fitted o no)
        * "auto" → ejecuta analyze_target_transformations() para detectar la mejor
    """

    if groups is not None and model_type in {"pyg_gine", "attentivefp", "dmpnn"}:
        raise ValueError("groups is supported by classical trainers; manage graph splits externally")
    if groups is not None and early_stopping_rounds is not None:
        raise ValueError("Grouped CV does not support internal early stopping yet")
    if groups is not None and isinstance(target_transform, str) and target_transform.lower() == "auto":
        raise ValueError("Grouped CV requires an explicit target_transform; auto selection is not fold-safe")

    if model_type == "pyg_gine":
        from pharmatoxai.pyg_training import PyGRegressor
        if tune or run_rfe or target_transform is not None:
            raise ValueError("PyG requires tune=False, run_rfe=False and target_transform=None")
        model = PyGRegressor(random_state=random_state, **dict(estimator_kwargs or {}))
        model.fit(X, y)
        return {"model": model, "model_type": model_type, "task": "regression",
                "history": model.history_}

    if model_type in ("attentivefp", "dmpnn"):
        from pharmatoxai.gnn_models import GraphQSARRegressor
        if tune or run_rfe or target_transform is not None:
            raise ValueError("GNN currently requires tune=False, run_rfe=False and target_transform=None")
        model = GraphQSARRegressor(model_type=model_type, random_state=random_state,
                                   **dict(estimator_kwargs or {}))
        model.fit(X, y)
        return {"model": model, "model_type": model_type, "task": "regression"}


    import numpy as np
    import pandas as pd
    import time
    import sklearn
    from datetime import datetime
    from sklearn.pipeline import Pipeline
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.model_selection import (
        KFold,
        RepeatedKFold,
        GridSearchCV,
        RandomizedSearchCV,
    )
    from sklearn.base import BaseEstimator

    start_timer = time.time()
    original_features = list(X.columns)
    selected_features = list(X.columns)

    # ------------------------------------------------------------------
    # saneo target
    # ------------------------------------------------------------------
    y = pd.Series(y)
    if groups is not None and not X.index.equals(y.index):
        raise ValueError("y and X must have identical indexes when groups is provided")
    mask = y.notna()
    Xc, yc = X.loc[mask], y.loc[mask]
    groups = _validated_groups(X, groups, y)
    if groups is not None:
        groups = groups[mask.to_numpy()]

    if yc.empty:
        raise ValueError("All target values are NaN.")
    
    # Imputation must be fitted by the pipeline separately in every CV fold.
    if impute_nan not in ("median", "mean", "mode", None):
        raise ValueError(f"Invalid impute_nan option: {impute_nan}. Use 'mean', 'median', 'mode', or None.")

    # ------------------------------------------------------------------
    # estimator base
    # ------------------------------------------------------------------
    estimator_kwargs = estimator_kwargs or {}
    base_estimator = _make_regressor(
        model_type=model_type,
        random_state=random_state,
        n_jobs=n_jobs,
        regularization_strength=regularization_strength,
        **estimator_kwargs,
    )

    if groups is not None and model_type.lower() in {"hist_gradient_boosting", "mlp"}:
        # Their built-in early stopping makes an ungrouped validation split.
        base_estimator.set_params(early_stopping=False)

    if early_stopping_rounds is not None:
        if model_type not in {"xgboost", "lgbm"}:
            raise ValueError("early_stopping_rounds only supported for xgboost/lgbm")
        base_estimator.set_params(
            early_stopping_rounds=early_stopping_rounds,
            validation_fraction=validation_fraction,
        )

    # ------------------------------------------------------------------
    # RFE externo (opcional)
    # ------------------------------------------------------------------
    min_features = None
    max_features = None
    target_n = None

    if run_rfe:
        if rfe_estimator is None:
            raise ValueError("RFE requires rfe_estimator")
        # RFE is constructed below as a pipeline step, never fitted on all
        # samples before GridSearchCV (which would leak target information).
        from sklearn.feature_selection import RFE
        from sklearn.linear_model import Lasso, ElasticNet
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

        rfe_estimators = {
            "lasso": Lasso(alpha=0.01, random_state=random_state, max_iter=10000),
            "stability_lasso": Lasso(alpha=0.01, random_state=random_state, max_iter=10000),
            "elasticnet": ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=random_state, max_iter=10000),
            "rf": RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=n_jobs),
            "gbr": GradientBoostingRegressor(random_state=random_state),
        }
        if rfe_estimator not in rfe_estimators:
            raise ValueError(f"Invalid rfe_estimator: {rfe_estimator}")
        if rfe_estimator == "stability_lasso":
            raise ValueError("stability_lasso RFE is not yet CV-safe; use rfe_estimator='lasso'")
        n_total = Xc.shape[1]
        min_features = rfe_min_features if rfe_min_features is not None else min(10, n_total)
        max_features = max_features_cap if max_features_cap is not None else n_total
        if not (1 <= min_features <= max_features <= n_total):
            raise ValueError("Invalid RFE feature bounds")
        target_n = max(min_features, min(max_features, int(n_total * 0.3)))
        rfe_selector = RFE(rfe_estimators[rfe_estimator], n_features_to_select=target_n, step=rfe_step)

    # ------------------------------------------------------------------
    # pipeline de features
    # ------------------------------------------------------------------
    steps: list[tuple[str, object]] = []
    if impute_nan is not None:
        from sklearn.impute import SimpleImputer
        steps.append(("imputer", SimpleImputer(
            strategy="most_frequent" if impute_nan == "mode" else impute_nan,
            keep_empty_features=True,
        )))
    variance_threshold = 0.01
    steps.append(("variance", VarianceThreshold(threshold=variance_threshold)))
    if run_rfe:
        steps.append(("rfe", rfe_selector))
    model_input_features = selected_features.copy()

    if _needs_scaling_regression(model_type):
        scaler = StandardScaler()  # Fixed choice; no whole-dataset kurtosis inspection before CV
        steps.append(("scaler", scaler))
    else:
        scaler = None

    steps.append(("estimator", base_estimator))
    pipe = Pipeline(steps)

    # ------------------------------------------------------------------
    # target transform (extended: string | transformer | auto)
    # ------------------------------------------------------------------
    transformer = None
    transformer_source = None

    if target_transform is None:
        transformer = None
        transformer_source = "none"

    elif isinstance(target_transform, str):
        if target_transform.lower() == "auto":
            from pharmatoxai.analysis import (
                analyze_target_transformations,
            )  # ajusta path si es distinto

            print("[INFO] Auto-detecting best target transformation...")
            best_transformer = analyze_target_transformations(
                yc, auto=True, verbose=False
            )
            transformer = best_transformer
            transformer_source = "auto"
        else:
            transformer = _make_target_transformer(target_transform, yc)
            transformer_source = target_transform

    elif isinstance(target_transform, BaseEstimator) or (
        hasattr(target_transform, "fit") and hasattr(target_transform, "transform")
    ):
        transformer = target_transform
        transformer_source = type(target_transform).__name__

    else:
        raise ValueError(
            f"Unsupported target_transform type: {type(target_transform)}. "
            "Expected str, sklearn-like transformer, or 'auto'."
        )

    if transformer is not None:
        model = TransformedTargetRegressor(
            regressor=pipe,
            transformer=transformer,
        )
    else:
        model = pipe

    # ------------------------------------------------------------------
    # CV object
    # ------------------------------------------------------------------
    if groups is not None:
        cv_obj = _group_cv(cv, repeats=cv_repeats)
        cv_folds = _group_folds(cv_obj, Xc, yc, groups)
    elif cv_repeats > 1:
        cv_obj = RepeatedKFold(
            n_splits=cv,
            n_repeats=cv_repeats,
            random_state=random_state,
        )
    
    else:
        cv_obj = KFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state,
        )

    # what if i want LeaveOneGroupOut? or a custom CV splitter? how to pass it? maybe cv can also accept an object? let's allow that some day
    
    # ------------------------------------------------------------------
    # scoring / refit
    # ------------------------------------------------------------------
    if isinstance(scoring, dict):
        if not scoring:
            raise ValueError("scoring must not be an empty dictionary")
        if refit_metric is None:
            refit_metric = next(iter(scoring))
        elif refit_metric not in scoring:
            raise ValueError("refit_metric must be a key in scoring")
    else:
        # A single scorer must use a boolean refit; None is invalid in
        # both GridSearchCV and RandomizedSearchCV (sklearn >= 1.4).
        refit_metric = True

    # ------------------------------------------------------------------
    # tuning
    # ------------------------------------------------------------------
    grid = _get_regression_param_grid(model_type)
    search_kwargs = search_kwargs or {}

    if tune and grid and search != "none":
        pref = "regressor__" if transformer is not None else ""
        param_grid = {f"{pref}estimator__{k}": v for k, v in grid.items()}

        if search == "random":
            model = RandomizedSearchCV(
                model,
                param_distributions=param_grid,
                n_iter=n_iter,
                scoring=scoring,
                refit=refit_metric,
                cv=cv_folds if groups is not None else cv_obj,
                n_jobs=n_jobs,
                random_state=random_state,
                **search_kwargs,
            )
        else:
            model = GridSearchCV(
                model,
                param_grid=param_grid,
                scoring=scoring,
                refit=refit_metric,
                cv=cv_folds if groups is not None else cv_obj,
                n_jobs=n_jobs,
                **search_kwargs,
            )
    else:
        param_grid = {}

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    model.fit(Xc, yc)

    training_time = time.time() - start_timer
    fitted_model = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    fitted_pipeline = (
        fitted_model.regressor_ if hasattr(fitted_model, "regressor_") else fitted_model
    )

    variance_step = (
        fitted_pipeline.named_steps.get("variance")
        if hasattr(fitted_pipeline, "named_steps")
        else None
    )
    if variance_step is not None and hasattr(variance_step, "get_support"):
        variance_support = variance_step.get_support()
        selected_features = list(np.array(selected_features)[variance_support])
    if run_rfe:
        rfe_support = fitted_pipeline.named_steps["rfe"].get_support()
        selected_features = list(np.array(selected_features)[rfe_support])

    # ------------------------------------------------------------------
    # Get final features used by model (after all transformations)
    # ------------------------------------------------------------------
    final_features_used = selected_features.copy()  # Features after RFE + VarianceThreshold
    try:
        # Try to get n_features_in_ from the estimator (sklearn models have this)
        if hasattr(fitted_model, "n_features_in_"):
            n_features_final = fitted_model.n_features_in_
            if n_features_final == len(final_features_used):
                pass  # Matches expected
            else:
                # May have been filtered further
                final_features_used = final_features_used[:n_features_final]
    except Exception:
        pass  # Use selected_features as fallback

    # ------------------------------------------------------------------
    # Extract CV info safely
    # ------------------------------------------------------------------
    if isinstance(cv_obj, (KFold, RepeatedKFold)):
        cv_info = {
            "n_splits": getattr(cv_obj, "n_splits", None),
            "n_repeats": getattr(cv_obj, "n_repeats", None)
            if hasattr(cv_obj, "n_repeats")
            else None,
            "shuffle": getattr(cv_obj, "shuffle", None),
            "random_state": getattr(cv_obj, "random_state", None),
        }
    else:
        cv_info = _extract_cv_params(cv_obj)

    # ------------------------------------------------------------------
    # performance metrics
    # ------------------------------------------------------------------
    y_pred = fitted_model.predict(Xc)
    performance = {
        "r2": float(sklearn.metrics.r2_score(yc, y_pred)),
        "rmse": float(np.sqrt(sklearn.metrics.mean_squared_error(yc, y_pred))),
        "mae": float(sklearn.metrics.mean_absolute_error(yc, y_pred)),
        "mape": float(sklearn.metrics.mean_absolute_percentage_error(yc, y_pred)),
    }

    # ------------------------------------------------------------------
    # artifact
    # ------------------------------------------------------------------
    artifact = {
        "model": fitted_model,
        "model_type": model_type,
        "hyperparameters": fitted_model.get_params(),
        "task": "regression",
        "features": {
            "original_features": original_features,
            "input_features_required_by_pipeline": model_input_features,
            "selected_features": selected_features,
            "final_features_used": final_features_used,  # ← Features ACTUALLY used by model
            "n_original": len(original_features),
            "n_input": len(model_input_features),
            "n_selected": len(selected_features),
            "n_final": len(final_features_used),
            "feature_reduction_method": "rfe" if run_rfe else "variance",
        },
        "input_features_required_by_pipeline": model_input_features,
        "selected_features": final_features_used,  # ← Use final features for top-level key
        "final_features_used": final_features_used,  # ← Explicit final features
        "feature_selection": {
            "used": bool(run_rfe),
            "method": "RFE" if run_rfe else None,
            "estimator": rfe_estimator if run_rfe else None,
            "step": rfe_step if run_rfe else None,
            "min_features": min_features,
            "max_features": max_features,
            "target_n": target_n,
        },
        "preprocessing": {
            "variance_threshold": variance_threshold,
            "scaler": None if scaler is None else type(scaler).__name__,
            "target_transform": transformer_source,
            "target_transform_type": (
                type(transformer).__name__ if transformer is not None else None
            ),
        },
        "training": {
            "cv_type": type(cv_obj).__name__,
            "cv_params": cv_info,
            "scoring": scoring,
            "random_state": random_state,
            "n_samples": int(Xc.shape[0]),
            "n_features_used": int(len(final_features_used)),  # ← Use final features count
            "early_stopping_rounds": early_stopping_rounds,
            "validation_fraction": validation_fraction,
            "regularization_strength": regularization_strength,
            "training_time": training_time,
            "training_datetime": datetime.now(),
        },
        "tuning": {
            "used": bool(tune and grid and search != "none"),
            "search_type": None if not (tune and grid and search != "none") else search,
            "n_iter": n_iter if search == "random" else None,
            "param_grid": param_grid,
            "best_score": getattr(model, "best_score_", None),
            "best_params": getattr(model, "best_params_", None),
        },
        "performance": performance,
        "performance_scope": "training_resubstitution",  # NOT external predictivity
        "performance_warning": "In-sample metrics; use an untouched holdout or outer CV for generalization.",
    }

    if groups is not None:
        artifact["training"]["n_groups"] = int(pd.Series(groups).nunique())
        artifact["fold_indices"] = cv_folds
    return artifact


def train_classification_model(*args, **kwargs):
    """Deprecated wrapper for train_qsar_classification()."""
    warnings.warn(
        "train_classification_model() is deprecated. "
        "Use train_qsar_classification() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return train_qsar_classification(*args, **kwargs)


def train_model_classification(*args, **kwargs):
    """Deprecated wrapper for train_qsar_classification()."""
    warnings.warn(
        "train_model_classification() is deprecated. "
        "Use train_qsar_classification() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return train_qsar_classification(*args, **kwargs)


def train_model(*args, **kwargs):
    """Deprecated wrapper for train_qsar_regression()."""
    warnings.warn(
        "train_model() is deprecated. Use train_qsar_regression() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return train_qsar_regression(*args, **kwargs)


def train_regression_model(*args, **kwargs):
    """Deprecated wrapper for train_qsar_regression()."""
    warnings.warn(
        "train_regression_model() is deprecated. Use train_qsar_regression() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return train_qsar_regression(*args, **kwargs)


def train_qsar_model(*args, **kwargs):
    """Deprecated wrapper for train_qsar_regression()."""
    warnings.warn(
        "train_qsar_model() is deprecated. Use train_qsar_regression() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return train_qsar_regression(*args, **kwargs)


def should_run_rfe(
    X: pd.DataFrame,
    *,
    min_pn_ratio: float = 5.0,
    min_mean_abs_corr: float = 0.25,
    max_pca_var_90: int | None = None,
    redundancy_threshold: float = 0.25,
    sample_corr_cap: int = 300,
    ignore_nan: bool = True,
    impute_nan: str = "median",  # "mean", "median", "mode", or None
    random_state: int = 42,
    verbose: bool = True,
    plot: bool = True,
):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    # --- selección numérica ---
    Xc = X.select_dtypes(include=[np.number])
    n, p = Xc.shape

    if n == 0 or p == 0:
        raise ValueError("X vacío o sin columnas numéricas")

    # --- NaN ---
    if ignore_nan:
        Xc = Xc.dropna()
    elif impute_nan:
        if impute_nan == "mean":
            Xc = Xc.fillna(Xc.mean())
        elif impute_nan == "median":
            Xc = Xc.fillna(Xc.median())
        else:
            raise ValueError("impute_nan inválido")
    else:
        raise ValueError("NaN sin manejo")

    # --------------------------------------------------
    # 1) p/n
    # --------------------------------------------------
    pn_ratio = p / n
    meets_pn = pn_ratio >= min_pn_ratio

    # --------------------------------------------------
    # 2) correlación
    # --------------------------------------------------
    Xcorr = Xc.sample(sample_corr_cap, axis=1, random_state=random_state) if p > sample_corr_cap else Xc
    corr = Xcorr.corr().values
    iu = np.triu_indices_from(corr, k=1)
    mean_abs_corr = np.mean(np.abs(corr[iu]))
    meets_corr = mean_abs_corr >= min_mean_abs_corr

    # --------------------------------------------------
    # 3) PCA
    # --------------------------------------------------
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xc)

    pca_full = PCA(svd_solver="full", random_state=random_state)
    pca_full.fit(Xs)

    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_90 = np.searchsorted(cum_var, 0.90) + 1

    max_pca_var_90 = max_pca_var_90 or int(redundancy_threshold * p)
    meets_pca = n_comp_90 >= max_pca_var_90

    # --------------------------------------------------
    decision = meets_pn or meets_corr or meets_pca

    # --------------------------------------------------
    # proxy ranking (no cambia lógica)
    # carga absoluta promedio en componentes principales
    loadings = np.abs(pca_full.components_[:n_comp_90])
    feature_scores = loadings.mean(axis=0)
    ranking = pd.Series(feature_scores, index=Xc.columns).sort_values(ascending=False)

    # --------------------------------------------------
    if verbose:
        print("\n[RFE check]")
        print(f"p/n: {pn_ratio:.2f} (thr={min_pn_ratio}) → {meets_pn}")
        print(f"mean|corr|: {mean_abs_corr:.3f} (thr={min_mean_abs_corr}) → {meets_corr}")
        print(f"PCA90 comps: {n_comp_90}/{p} (thr={max_pca_var_90}) → {meets_pca}")
        print(f"Decision: {decision}\n")

    # --------------------------------------------------
    if plot:
        import seaborn as sns
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.lineplot(x=range(1, len(cum_var) + 1), y=cum_var, marker="o", ax=ax)

        ax.axhline(0.90, linestyle="--", color="red", alpha=0.5)
        ax.axvline(n_comp_90 - 1, linestyle="--", color="red")

        ax.set_xlabel("Component")
        ax.set_ylabel("Cumulative variance")
        ax.set_title(f"PCA redundancy (90% @ {n_comp_90}/{p} features)")

        # anotación directa (clave visual)
        frac = n_comp_90 / p
        ax.text(
            0.6 * len(cum_var),
            0.5,
            f"{frac:.2%} of features explain 90% variance",
            fontsize=9,
        )

        plt.tight_layout()
        plt.show()

    # --------------------------------------------------
    analysis = {
        "pn_ratio": pn_ratio,
        "mean_abs_corr": mean_abs_corr,
        "n_comp_90": n_comp_90,
        "meets_pn_ratio": meets_pn,
        "meets_mean_abs_corr": meets_corr,
        "meets_pca_var_90": meets_pca,
        "final_decision": decision,
        "pca_feature_ranking": ranking,  # proxy útil
    }

    return analysis


def cross_validate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv=5,  # KFold(n_splits=5, shuffle=True, random_state=42) is also allowed and means 5-fold CV with shuffling
    kfold_shuffle: bool = True,
    test_size: Optional[float] = None,  # NEW: Validation fraction (e.g., 0.2 for 80:20 train:test)
    train_size: Optional[float] = None,  # NEW: Training fraction (alternative to test_size)
    stratify: bool = False,  # NEW: Use StratifiedKFold for classification/stratified regression
    return_train_score: bool = True,
    verbose: int = 1,
    manage_nan: str = "median",  # "mean", "median", "drop" or None
    return_estimator: bool = True,
    random_state: int = 42,  # NEW: Random state for reproducibility
    groups=None,
) -> Dict[str, pd.DataFrame]:
    """
    Cross-validate a regression model and return detailed metrics.

    Args:
        model: Trained model to cross-validate
        X: Feature matrix
        y: Target vector
        cv: Number of folds or custom cross-validator object.
            If int, n_splits = cv. Ignored if test_size or train_size provided.
        kfold_shuffle: If True, shuffle data in KFold (default: True)
        test_size: Validation fraction (float 0-1, e.g., 0.2 for 80:20 train:test).
                   If provided, cv is ignored and n_splits = 1/test_size.
                   Example: test_size=0.25 → 4-fold CV with 75% train, 25% validation
        train_size: Training fraction (float 0-1, alternative to test_size).
                    If provided, test_size = 1 - train_size
        stratify: If True, use StratifiedKFold (useful for imbalanced data)
        return_train_score: If True, return training scores
        verbose: Verbosity level
        manage_nan: How to handle NaN values in the feature matrix
                   ("mean", "median", "mode", or None)
        return_estimator: If True, return fitted estimators
        groups: Optional aligned chemical groups for grouped cross-validation.
        random_state: Seed for reproducibility (default: 42)
    
    Returns:
        Dict with summary, detailed results, and cv objects

    Examples:
        # Standard k-fold (5 folds)
        >>> results = cross_validate_model(model, X, y, cv=5)
        
        # 80:20 train:validation split, 5 repetitions
        >>> results = cross_validate_model(model, X, y, test_size=0.2)
        
        # 70:30 train:validation with stratification
        >>> results = cross_validate_model(model, X, y, train_size=0.7, stratify=True)
        
        # Custom cross-validator
        >>> from sklearn.model_selection import StratifiedKFold
        >>> cv_obj = StratifiedKFold(n_splits=3, shuffle=True)
        >>> results = cross_validate_model(model, X, y, cv=cv_obj)

    """
    # 1. Scoring dictionary for regression metrics
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": "neg_mean_absolute_percentage_error",
        "explained_variance": "explained_variance",
        "q2": "r2",  # Q² is often just R² on test set
    }

    start_time = time.time()

    print("\nStarting cross-validation...")

    from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, GridSearchCV, RandomizedSearchCV

    groups = _validated_groups(X, groups, y)
    if groups is not None and isinstance(model, (GridSearchCV, RandomizedSearchCV)):
        raise ValueError("Use validate_qsar_external_cv for grouped nested searches")

    # Each CV clone fits its imputer on the training fold only.
    # Never compute imputation statistics on the full CV dataset.
    if manage_nan not in {"median", "mean", "mode", None}:
        raise ValueError(f"Invalid manage_nan option: {manage_nan}. Use 'mean', 'median', 'mode', or None.")
    if manage_nan is not None:
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.base import clone

        # A mode strategy corresponds to SimpleImputer's 'most_frequent'.
        strategy = "most_frequent" if manage_nan == "mode" else manage_nan
        model = Pipeline([
            ("cv_imputer", SimpleImputer(strategy=strategy, keep_empty_features=True)),
            ("cv_model", clone(model)),
        ])

    # ========================================================================
    # NEW LOGIC: Handle test_size, train_size, stratify parameters
    # ========================================================================
    if isinstance(cv, int):
        # Handle test_size and train_size parameters
        if test_size is not None and train_size is not None:
            raise ValueError("Cannot specify both test_size and train_size. Choose one.")
        
        # If train_size provided, convert to test_size
        if train_size is not None:
            if not (0 < train_size < 1):
                raise ValueError(f"train_size must be between 0 and 1, got {train_size}")
            test_size = 1 - train_size
        
        # If test_size provided, calculate n_splits
        if test_size is not None:
            if not (0 < test_size < 1):
                raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
            # n_splits = 1 / test_size (e.g., test_size=0.2 → 5 folds)
            n_splits = max(2, int(1 / test_size))
            print(f"Using test_size={test_size:.1%} → {n_splits}-fold CV (train={1-test_size:.1%})")
        else:
            n_splits = cv
            print(f"Using cv={cv}-fold CV (standard k-fold)")
        
        # Create appropriate cross-validator
        if groups is not None:
            cv = _group_cv(n_splits)
        elif stratify:
            cv = StratifiedKFold(
                n_splits=n_splits, 
                shuffle=kfold_shuffle, 
                random_state=random_state
            )
            print(f"Using StratifiedKFold with {n_splits} splits (shuffle={kfold_shuffle})")
        else:
            cv = KFold(
                n_splits=n_splits, 
                shuffle=kfold_shuffle, 
                random_state=random_state
            )
            print(f"Using KFold with {n_splits} splits (shuffle={kfold_shuffle})")
    
    # If cv is already a custom object, validate it
    else:
        if test_size is not None or train_size is not None:
            print("Warning: test_size/train_size ignored when custom cv object provided")
        print(f"Using custom cross-validator: {type(cv).__name__}")

    cv_folds = _group_folds(_group_cv(cv), X, y, groups) if groups is not None else None
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv_folds if cv_folds is not None else cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=return_train_score,
        return_estimator=True,
        verbose=verbose,
        pre_dispatch="2*n_jobs",
        error_score='raise',  # QSAR: detect model failures early
    )

    results = {}
    metrics = list(scoring.keys())

    time_elapsed = time.time() - start_time
    print(f"\nCross-validation {cv} completed in {time_elapsed:.2f} seconds.\n")
    # aprox time per fold
    n_folds = len(cv_folds) if cv_folds is not None else (cv.get_n_splits() if hasattr(cv, "get_n_splits") else cv)
    print(f"Approx. time per fold: {time_elapsed / n_folds:.2f} seconds.")

    for metric in metrics:
        # 2. Logic to handle sign inversion for negative metrics
        should_invert = metric.startswith("neg_")

        test_scores = (
            -cv_results[f"test_{metric}"]
            if should_invert
            else cv_results[f"test_{metric}"]
        )
        train_scores = (
            -cv_results[f"train_{metric}"]
            if should_invert
            else cv_results[f"train_{metric}"]
        )

        n_folds = len(cv_folds) if cv_folds is not None else (cv.get_n_splits() if hasattr(cv, "get_n_splits") else cv)

        df_metric = pd.DataFrame(
            {
                "fold": range(1, n_folds + 1),
                "train_score": train_scores,
                "test_score": test_scores,
            }
        )
        # Clean metric name for output dictionary
        clean_name = metric.replace("neg_", "")
        results[clean_name] = df_metric

    # SUMMARY
    print(f"CV COMPLETO ({cv}-fold) - {type(model).__name__}")

    summary = pd.DataFrame(
        {
            "Metric": ["R²", "RMSE", "MAE", "MAPE(%)", "Expl.Var", "Q²"],
            "Test_Mean": [
                results["r2"]["test_score"].mean(),
                results["rmse"]["test_score"].mean(),
                results["mae"]["test_score"].mean(),
                results["mape"]["test_score"].mean() * 100,
                results["explained_variance"]["test_score"].mean(),
                results["q2"]["test_score"].mean(),
            ],
            "Test_Std": [
                results["r2"]["test_score"].std(),
                results["rmse"]["test_score"].std(),
                results["mae"]["test_score"].std(),
                results["mape"]["test_score"].std() * 100,
                results["explained_variance"]["test_score"].std(),
                results["q2"]["test_score"].std(),
            ],
            "Train_Mean": [
                results["r2"]["train_score"].mean(),
                results["rmse"]["train_score"].mean(),
                results["mae"]["train_score"].mean(),
                results["mape"]["train_score"].mean() * 100,
                results["explained_variance"]["train_score"].mean(),
                results["q2"]["train_score"].mean(),
            ],
            "Overfitting(Gap)": [
                results["r2"]["train_score"].mean()
                - results["r2"]["test_score"].mean(),
                "-",
                "-",
                "-",
                "-",
                "-",
            ],
        }
    )

    if return_estimator:
        print(f"First fold estimator from CV: {cv_results['estimator'][0]}")
    
    # QSAR-specific metrics
    print("QSAR Quality Metrics:")
    print(f"  Q² (CV R²): {results['r2']['test_score'].mean():.4f}")
    print(f"  RMSE_CV: {results['rmse']['test_score'].mean():.4f}")
    print(f"  Overfitting gap (R²_train - Q²): {summary['Overfitting(Gap)'][0]:.4f}")

    return {
        "summary": summary,
        "detailed": results,
        "cv_objects": cv_results,
        **({"fold_indices": cv_folds} if cv_folds is not None else {}),
    }


def cross_validate_classification_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv=5,
    kfold_shuffle: bool = True,
    return_train_score: bool = True,
    verbose: int = 1,
    return_estimator: bool = True,
    groups=None,
) -> Dict[str, Any]:
    """
    Cross-validate a QSAR classification model and return detailed metrics including per-class metrics.

    Args:
        model: Trained classifier (pipeline, XGBClassifier, etc.)
        X: Feature matrix
        y: Target vector (categorical or encoded)
        cv: Number of folds or StratifiedKFold object
        kfold_shuffle: Shuffle data before splitting
        return_train_score: Include train scores in output
        verbose: Verbosity level
        return_estimator: Return fitted estimators per fold
        groups: Optional aligned chemical groups for grouped cross-validation.

    Returns:
        Dict with 'summary', 'detailed' (per-metric DataFrames), 'cv_objects', 
        'label_encoder', 'n_classes', and 'per_class_metrics'.
    """

    import time
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV, RandomizedSearchCV

    groups = _validated_groups(X, groups, y)
    if groups is not None and isinstance(model, (GridSearchCV, RandomizedSearchCV)):
        raise ValueError("Use validate_qsar_external_cv for grouped nested searches")

    # --- Encode labels if necessary ---
    y = pd.Series(y)
    le = None
    class_names = None
    
    if y.dtype.kind in {"O", "U"} or str(y.dtype).startswith("category"):
        le = LabelEncoder()
        y_fit = le.fit_transform(y.values)
        class_names = le.classes_
    else:
        y_fit = y.values
        class_names = np.unique(y_fit)
    
    n_classes = len(class_names)
    is_binary = n_classes == 2

    # --- Scoring dictionary ---
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_weighted": "precision_weighted",
        "recall_weighted": "recall_weighted",
        "f1_weighted": "f1_weighted",
        "roc_auc_ovr": "roc_auc_ovr_weighted",
    }

    # --- Cross-validation setup ---
    if groups is not None:
        cv = _group_cv(cv, classification=True, shuffle=kfold_shuffle)
    elif isinstance(cv, int):
        cv = StratifiedKFold(n_splits=cv, shuffle=kfold_shuffle, random_state=42 if kfold_shuffle else None)

    # Materialize splits once so aggregate CV metrics and per-class metrics
    # use the exact same folds.
    cv_splits = _group_folds(cv, X, y_fit, groups) if groups is not None else list(cv.split(X, y_fit))
    if groups is not None:
        for train, valid in cv_splits:
            if len(np.unique(y_fit[train])) != n_classes or len(np.unique(y_fit[valid])) != n_classes:
                raise ValueError("Grouped classification CV requires all classes in every fold; reduce cv or review groups")
    n_splits = len(cv_splits)

    start_time = time.time()

    cv_results = cross_validate(
        model,
        X,
        y_fit,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=return_train_score,
        return_estimator=return_estimator,
        verbose=verbose,
        pre_dispatch="2*n_jobs",
        error_score="raise",
    )

    elapsed = time.time() - start_time
    print(f"\nCross-validation ({n_splits} folds) completed in {elapsed:.2f} seconds.\n")

    # --- Organize results ---
    results = {}
    metrics = list(scoring.keys())
    for metric in metrics:
        results[metric] = pd.DataFrame({
            "fold": range(1, n_splits + 1),
            "train_score": cv_results[f"train_{metric}"],
            "test_score": cv_results[f"test_{metric}"],
        })

    # --- Summary ---
    summary = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Balanced Accuracy",
            "Precision (Weighted)",
            "Recall (Weighted)",
            "F1 (Weighted)",
            "ROC-AUC (OvR Weighted)"
        ],
        "Test_Mean": [results[m]["test_score"].mean() for m in metrics],
        "Test_Std": [results[m]["test_score"].std() for m in metrics],
        "Train_Mean": [results[m]["train_score"].mean() for m in metrics],
        "Overfitting(Gap)": [
            results["accuracy"]["train_score"].mean() - results["accuracy"]["test_score"].mean(),
            results["balanced_accuracy"]["train_score"].mean() - results["balanced_accuracy"]["test_score"].mean(),
            "-", "-", "-", "-"
        ]
    })

    # --- Calcular métricas por clase usando exactamente los folds de CV ---
    per_class_metrics = {}
    if return_estimator and "estimator" in cv_results:
        from sklearn.metrics import precision_score, recall_score, f1_score

        fold_estimators = cv_results["estimator"]

        if len(fold_estimators) != n_splits:
            raise ValueError(
                "Fold estimators count does not match number of CV splits. "
                "Cannot compute aligned per-class metrics."
            )

        precision_per_class_all_folds = []
        recall_per_class_all_folds = []
        f1_per_class_all_folds = []

        X_array = None
        for fold_idx, (_, test_idx) in enumerate(cv_splits):
            if hasattr(X, "iloc"):
                X_test = X.iloc[test_idx]
            else:
                if X_array is None:
                    X_array = np.asarray(X)
                X_test = X_array[test_idx]

            y_test = y_fit[test_idx]
            estimator = fold_estimators[fold_idx]
            y_pred = estimator.predict(X_test)

            precision_pc = precision_score(y_test, y_pred, average=None, zero_division=0)
            recall_pc = recall_score(y_test, y_pred, average=None, zero_division=0)
            f1_pc = f1_score(y_test, y_pred, average=None, zero_division=0)

            precision_per_class_all_folds.append(precision_pc)
            recall_per_class_all_folds.append(recall_pc)
            f1_per_class_all_folds.append(f1_pc)

        precision_per_class_all_folds = np.array(precision_per_class_all_folds)
        recall_per_class_all_folds = np.array(recall_per_class_all_folds)
        f1_per_class_all_folds = np.array(f1_per_class_all_folds)

        per_class_metrics = {
            "precision_per_class": [float(p) for p in precision_per_class_all_folds.mean(axis=0)],
            "recall_per_class": [float(r) for r in recall_per_class_all_folds.mean(axis=0)],
            "f1_per_class": [float(f) for f in f1_per_class_all_folds.mean(axis=0)],
            "precision_per_class_std": [float(p) for p in precision_per_class_all_folds.std(axis=0)],
            "recall_per_class_std": [float(r) for r in recall_per_class_all_folds.std(axis=0)],
            "f1_per_class_std": [float(f) for f in f1_per_class_all_folds.std(axis=0)],
        }

    print("=== QSAR Classification Cross-Validation Summary ===")
    print(f"Classes: {n_classes} | Binary: {is_binary}")
    print(f"Mean Accuracy: {results['accuracy']['test_score'].mean():.4f}")
    print(f"Balanced Accuracy: {results['balanced_accuracy']['test_score'].mean():.4f}")
    print(f"Weighted F1: {results['f1_weighted']['test_score'].mean():.4f}")
    print(f"ROC-AUC (OvR): {results['roc_auc_ovr']['test_score'].mean():.4f}")
    print(f"Overfitting gap (Accuracy): {summary['Overfitting(Gap)'][0]:.4f}")
    
    # Print per-class metrics if available
    if per_class_metrics:
        print("\n--- Per-Class Metrics (Mean ± Std) ---")
        class_labels = list(class_names) if class_names is not None else list(range(n_classes))
        for i, class_label in enumerate(class_labels):
            if i < len(per_class_metrics.get("precision_per_class", [])):
                prec = per_class_metrics["precision_per_class"][i]
                prec_std = per_class_metrics.get("precision_per_class_std", [0]*n_classes)[i]
                rec = per_class_metrics["recall_per_class"][i]
                rec_std = per_class_metrics.get("recall_per_class_std", [0]*n_classes)[i]
                f1 = per_class_metrics["f1_per_class"][i]
                f1_std = per_class_metrics.get("f1_per_class_std", [0]*n_classes)[i]
                print(f"  Class {class_label}: Prec={prec:.4f}±{prec_std:.4f} | Rec={rec:.4f}±{rec_std:.4f} | F1={f1:.4f}±{f1_std:.4f}")

    return {
        "summary": summary,
        "detailed": results,
        "cv_objects": cv_results,
        **({"fold_indices": cv_splits} if groups is not None else {}),
        "label_encoder": le,
        "n_classes": n_classes,
        "class_names": class_names,
        "is_binary": is_binary,
        "per_class_metrics": per_class_metrics,
    }


def _run_fold(
    fold,
    model,
    X,
    y,
    tr_idx,
    te_idx,
    metrics,
    is_binary,
    avg,
    needs_proba,
):
    import numpy as np
    from sklearn.base import clone
    from sklearn.metrics import (
        f1_score,
        log_loss,
        recall_score,
        roc_auc_score,
        accuracy_score,
        precision_score,
        balanced_accuracy_score,
    )

    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

    clf = clone(model)
    clf.fit(X_tr, y_tr)

    y_tr_pred = clf.predict(X_tr)
    y_te_pred = clf.predict(X_te)

    if needs_proba and hasattr(clf, "predict_proba"):
        y_tr_proba = clf.predict_proba(X_tr)
        y_te_proba = clf.predict_proba(X_te)
    else:
        y_tr_proba = y_te_proba = None

    row = {"fold": fold}

    for split, y_true, y_pred, y_proba in (
        ("train", y_tr, y_tr_pred, y_tr_proba),
        ("test", y_te, y_te_pred, y_te_proba),
    ):
        p = f"{split}_"

        if "accuracy" in metrics:
            row[p + "accuracy"] = accuracy_score(y_true, y_pred)

        if "balanced_accuracy" in metrics:
            row[p + "balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)

        if "f1" in metrics:
            row[p + "f1"] = f1_score(y_true, y_pred, average=avg)

        if "precision" in metrics:
            row[p + "precision"] = precision_score(y_true, y_pred, average=avg)

        if "recall" in metrics:
            row[p + "recall"] = recall_score(y_true, y_pred, average=avg)

        if "roc_auc" in metrics:
            if y_proba is None:
                row[p + "roc_auc"] = np.nan
            else:
                if is_binary:
                    row[p + "roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    row[p + "roc_auc"] = roc_auc_score(
                        y_true, y_proba, multi_class="ovr"
                    )

        if "log_loss" in metrics:
            row[p + "log_loss"] = (
                np.nan if y_proba is None else log_loss(y_true, y_proba)
            )

    return row, clf

def cross_validate_classification(
    model,
    X,
    y,
    cv=5,
    random_state=42,
    metrics=("accuracy", "balanced_accuracy", "f1", "roc_auc"),
    return_models=False,
    n_jobs=11,
):
    import numpy as np
    import pandas as pd

    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import (
        f1_score,
        log_loss,
        recall_score,
        roc_auc_score,
        accuracy_score,
        precision_score,
        balanced_accuracy_score,
    )
    from joblib import Parallel, delayed

    print(f"Starting classification CV with {cv} folds...")

    n_classes = y.nunique()
    is_binary = n_classes == 2
    avg = "binary" if is_binary else "weighted"
    needs_proba = any(m in metrics for m in ("roc_auc", "log_loss"))

    skf = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state,
    )

    def _one_fold(fold_idx, tr_idx, te_idx):
        clf = clone(model)
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        clf.fit(X_tr, y_tr)
        y_tr_pred = clf.predict(X_tr)
        y_te_pred = clf.predict(X_te)

        if needs_proba and hasattr(clf, "predict_proba"):
            y_tr_proba = clf.predict_proba(X_tr)
            y_te_proba = clf.predict_proba(X_te)
        else:
            y_tr_proba = y_te_proba = None

        row = {"fold": fold_idx}

        for split, y_true, y_pred, y_proba in (
            ("train", y_tr, y_tr_pred, y_tr_proba),
            ("test", y_te, y_te_pred, y_te_proba),
        ):
            p = f"{split}_"
            if "accuracy" in metrics:
                row[p + "accuracy"] = accuracy_score(y_true, y_pred)
            if "balanced_accuracy" in metrics:
                row[p + "balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
            if "f1" in metrics:
                row[p + "f1"] = f1_score(y_true, y_pred, average=avg)
            if "precision" in metrics:
                row[p + "precision"] = precision_score(y_true, y_pred, average=avg)
            if "recall" in metrics:
                row[p + "recall"] = recall_score(y_true, y_pred, average=avg)
            if "roc_auc" in metrics:
                if y_proba is None:
                    row[p + "roc_auc"] = np.nan
                else:
                    if is_binary:
                        row[p + "roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
                    else:
                        row[p + "roc_auc"] = roc_auc_score(
                            y_true, y_proba, multi_class="ovr"
                        )
            if "log_loss" in metrics:
                row[p + "log_loss"] = (
                    np.nan if y_proba is None else log_loss(y_true, y_proba)
                )

        return row, clf

    splits = list(skf.split(X, y))

    results_and_models = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_one_fold)(i + 1, tr_idx, te_idx)
        for i, (tr_idx, te_idx) in enumerate(splits)
    )

    rows = [r for r, _ in results_and_models]
    fitted_models = [m for _, m in results_and_models]

    results = pd.DataFrame(rows)

    summary = (
        results.drop(columns=["fold"])
        .filter(regex="^test_")
        .agg(["mean", "std"])
        .T.reset_index()
        .rename(columns={"index": "metric"})
    )

    if return_models:
        return results, summary, fitted_models

    return results, summary




def save_experiment(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: Any = None,
    cv_results: Dict = None,
    ad_flags: pd.DataFrame = None,
    thresholds: Dict = None,
    feature_names: list = None,
    output_dir: str = "experiment_complete",
    experiment_name: str = None,
    compress: bool = False,
) -> Dict[str, str]:
    """
    Save EVERYTHING to reconstruct complete QSAR experiment.

    Includes: model, data, scaler, CV, AD, metadata.

    TODO: Add ONNX export for deployment in production environments
    TODO: Add automatic report generation (PDF/HTML) with metrics and plots
    TODO: Consider storing feature importance rankings for interpretability

    Args:
        model: Trained model
        X_train, X_test, y_train, y_test: Complete datasets
        scaler: Scaler used (StandardScaler, etc.)
        cv_results: Results from cross_validate_model()
        ad_flags, thresholds: Applicability Domain
        feature_names: List of feature names
        output_dir: Output directory
        experiment_name: Experiment name (auto-generated if None)
        compress: If True, compress experiment to zip

    Returns:
        Dict with paths of saved files

    Example:
        saved = save_experiment(
            model, X_train, X_test, y_train, y_test, experiment_name="exp_v1"
        )
    """
    from pharmatoxai.model_persistence import save_model

    if experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"qsar_experiment_{timestamp}"

    saved_files = save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path=output_dir,
        model_name=experiment_name,
        scaler=scaler,
        cv_results=cv_results,
        ad_flags=ad_flags,
        ad_thresholds=thresholds,
        feature_names=feature_names,
        compress=compress,
    )

    # Legacy alias expected by training.save_experiment callers.
    if "ad_thresholds" in saved_files and "thresholds" not in saved_files:
        saved_files["thresholds"] = saved_files["ad_thresholds"]

    return saved_files


def load_experiment(experiment_path: str, print_info: bool = False) -> Dict[str, Any]:
    """
    Load complete experiment for reproduction.

    Args:
        experiment_path: Folder of saved experiment
        print_info: If True, print summary of loaded experiment

    Returns:
        Dict with model, data, scaler, CV, AD, etc.

    Example:
        loaded = load_experiment('experiment_complete/permeability_model_v1')
    """
    from pharmatoxai.model_persistence import load_model

    loaded_raw = load_model(
        model_path=experiment_path,
        load_data=True,
        load_scaler=True,
        load_cv_results=True,
        load_ad_info=True,
        load_metrics=False,
        verbose=False,
    )

    loaded: Dict[str, Any] = {
        "model": loaded_raw["model"],
        "X_train": loaded_raw.get("X_train"),
        "X_test": loaded_raw.get("X_test"),
        "y_train": loaded_raw.get("y_train"),
        "y_test": loaded_raw.get("y_test"),
    }

    if "scaler" in loaded_raw:
        loaded["scaler"] = loaded_raw["scaler"]
    if "cv_results" in loaded_raw:
        loaded["cv_results"] = loaded_raw["cv_results"]
    if "ad_flags" in loaded_raw:
        loaded["ad_flags"] = loaded_raw["ad_flags"]
    if "ad_thresholds" in loaded_raw:
        loaded["thresholds"] = loaded_raw["ad_thresholds"]

    metadata = loaded_raw.get("metadata", {})
    if print_info:
        experiment_label = metadata.get("model_name", os.path.basename(experiment_path))
        n_train = metadata.get("n_train_samples", metadata.get("n_train", "Unknown"))
        n_test = metadata.get("n_test_samples", metadata.get("n_test", "Unknown"))
        print(f"✅ Experimento cargado: {experiment_label}")
        print(f"📊 {n_train} train, {n_test} test samples")

    print(f"Modelo: {type(loaded['model']).__name__}")

    return loaded


# =======================
# ==== Multi-model training and ensemble ====
# =======================


def create_ensemble(
    models: Dict[str, Any], model_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Create an ensemble from a dictionary of trained models.

    This function allows selecting specific models from a collection of trained
    models to create an ensemble. If no specific models are selected, all
    models in the dictionary are used.

    Args:
        models: Dictionary with model names as keys and trained models as values
        model_names: List of model names to include in the ensemble. If None,
                    all models in the dictionary are included

    Returns:
        Dictionary containing:
        - 'models': Dictionary of selected models
        - 'model_names': List of model names in the ensemble
        - 'n_models': Number of models in the ensemble

    Example:
        >>> all_models = train_multiple_models(X_train, y_train)
        >>> ensemble = create_ensemble(all_models, model_names=['xgboost', 'random_forest'])
        >>> print(f"Ensemble has {ensemble['n_models']} models")
    """
    if model_names is None:
        model_names = list(models.keys())

    selected_models = {}

    for name in model_names:
        if name not in models:
            print(
                f"[create_ensemble] Warning: Model '{name}' not found in models dictionary. Skipping."
            )
            continue
        selected_models[name] = models[name]

    if not selected_models:
        raise ValueError("No valid models selected for ensemble. Check model names.")

    ensemble = {
        "models": selected_models,
        "model_names": list(selected_models.keys()),
        "n_models": len(selected_models),
    }

    print(f"[create_ensemble] Ensemble created with {ensemble['n_models']} models:")
    for name in ensemble["model_names"]:
        print(f"  - {name}")

    return ensemble


def ensemble_predict_with_interval(
    ensemble: Dict[str, Any],
    X: pd.DataFrame,
    confidence: float = 0.95,
    aggregation: str = "mean",
) -> Dict[str, np.ndarray]:
    """
    Make predictions using an ensemble of models and compute prediction intervals.

    This function generates predictions from each model in the ensemble and
    combines them to produce a final prediction with confidence intervals.
    The interval represents the uncertainty across different models.

    Note: Prediction intervals are calculated using a normal approximation based
    on the standard deviation of predictions across models. This is appropriate
    when models produce reasonably consistent predictions. For highly divergent
    models, the actual coverage may differ from the nominal confidence level.

    Args:
        ensemble: Ensemble dictionary created by create_ensemble()
        X: Feature matrix for prediction (pandas DataFrame)
        confidence: Confidence level for prediction interval (default: 0.95)
        aggregation: Method to aggregate predictions ('mean' or 'median')

    Returns:
        Dictionary containing:
        - 'predictions': Final aggregated predictions
        - 'lower_bound': Lower bound of prediction interval
        - 'upper_bound': Upper bound of prediction interval
        - 'std': Standard deviation across models
        - 'individual_predictions': Dictionary with predictions from each model

    Example:
        >>> ensemble = create_ensemble(models, model_names=['xgboost', 'random_forest'])
        >>> results = ensemble_predict_with_interval(ensemble, X_test, confidence=0.95)
        >>> y_pred = results['predictions']
        >>> lower = results['lower_bound']
        >>> upper = results['upper_bound']
        >>> print(f"Prediction: {y_pred[0]:.2f} [{lower[0]:.2f}, {upper[0]:.2f}]")
    """
    if "models" not in ensemble:
        raise ValueError(
            "Invalid ensemble dictionary. Use create_ensemble() to create a valid ensemble."
        )

    models = ensemble["models"]
    model_names = ensemble["model_names"]

    print(f"[ensemble_predict] Generating predictions from {len(models)} models...")

    # Collect predictions from each model
    individual_predictions = {}
    predictions_array = []

    for name in model_names:
        model = models[name]
        try:
            y_pred = model.predict(X)
            individual_predictions[name] = y_pred
            predictions_array.append(y_pred)
            print(f"[ensemble_predict]   [OK] {name}: {len(y_pred)} predictions")
        except Exception as e:
            print(f"[ensemble_predict]   [ERROR] Error with {name}: {str(e)}")
            continue

    if not predictions_array:
        raise ValueError("No successful predictions from any model in the ensemble.")

    # Convert to numpy array for easier manipulation (shape: n_models x n_samples)
    predictions_array = np.array(predictions_array)

    # Aggregate predictions
    if aggregation == "mean":
        final_predictions = np.mean(predictions_array, axis=0)
    elif aggregation == "median":
        final_predictions = np.median(predictions_array, axis=0)
    else:
        raise ValueError(
            f"Unknown aggregation method: {aggregation}. Use 'mean' or 'median'."
        )

    # Calculate standard deviation across models
    std_predictions = np.std(predictions_array, axis=0)

    # Calculate prediction intervals using normal approximation
    z_score = norm.ppf((1 + confidence) / 2)
    margin = z_score * std_predictions

    lower_bound = final_predictions - margin
    upper_bound = final_predictions + margin

    print(f"[ensemble_predict] Aggregation: {aggregation}")
    print(f"[ensemble_predict] Confidence level: {confidence * 100}%")
    print(
        f"[ensemble_predict] Mean std across predictions: {np.mean(std_predictions):.4f}"
    )

    return {
        "predictions": final_predictions,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "std": std_predictions,
        "individual_predictions": individual_predictions,
    }


# ============================================================
# Classification Training Functions
# ============================================================
def train_qsar_classification(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost", # 'xgboost', 'lgbm', 'random_forest', 'elasticnet', 'svc'
    *,
    tune: bool = False, # Whether to perform hyperparameter tuning with GridSearchCV
    cv: int = 5, # Number of CV folds,the greater the better but more time consuming. For quick tests, use cv=3.
    cv_repeats: int = 1, # Number of CV repeats (for RepeatedStratifiedKFold)
    cv_shuffle: bool = True, # Whether to shuffle data before CV splitting
    run_rfe: bool = False, # Whether to run RFE feature selection before training (QSAR-specific)
    rfe_min_features: int | None = None, # Minimum features for RFE (if run_rfe=True)
    rfe_use_stability: bool = False, # Whether to use stability selection in RFE (QSAR-specific)
    rfe_max_features: int | None = None, # Maximum features for RFE (if run_rfe=True)
    rfe_step: float = 0.1, # Step size for RFE (fraction of features to remove each iteration)
    scoring: str | None = None, # Scoring metric for CV (default: 'roc_auc' for binary, 'roc_auc_ovr_weighted' for multiclass)
    n_jobs: int = -1,
    random_state: int = 42,
    regularization_strength: float | None = None,  # opcional: multiplier para regularización (mejora CV)
    balance_classes: bool = True, # Si True, se aplicará class_weight='balanced' para manejar clases desbalanceadas
    use_smote: bool = False, # if True, apply SMOTE oversampling within the pipeline to handle class imbalance (alternative to class_weight) can be used together for very imbalanced datasets
    class_weight: str | dict | None = "balanced", # Class weight strategy for models that support it (e.g., 'balanced', 'balanced_subsample', or dict of class weights)
    impute_nan: str | None = None, # Strategy for handling NaN values in features ('median', 'mean', 'drop', or None)
    early_stopping_rounds: int | None = None, # For tree-based models, number of rounds for early stopping based on validation set
    verbose: bool = True,
    groups=None,
):
    """
    Train and cross-validate a QSAR classification model (stable RFE version).
    Handles SMOTE, external RFE, class weights, and CV metrics.

    groups: optional aligned chemical group labels; uses StratifiedGroupKFold
    for integer cv. Nested tuning propagates groups to every inner search.
    Grouped CV requires cv_repeats=1 and no early stopping.

    Example usage:
        Minimal training with default settings:
        >>> results = train_qsar_classification(X, y)

        With RFE and SMOTE:
        >>> results = train_qsar_classification(X, y, run_rfe=True, use_smote=True)

        With hyperparameter tuning and early stopping:
        >>> results = train_qsar_classification(X, y, tune=True, early_stopping_rounds=10)

    """

    import time
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from imblearn.over_sampling import SMOTE
    from sklearn.preprocessing import LabelEncoder
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate, train_test_split

    start_time = time.time()
    original_features = list(X.columns)
    selected_features = list(X.columns)

    # --- Clean target ---
    y = pd.Series(y)
    if groups is not None and not X.index.equals(y.index):
        raise ValueError("y and X must have identical indexes when groups is provided")
    mask = y.notna()
    Xc, yc = X.loc[mask], y.loc[mask]
    groups = _validated_groups(X, groups, y)
    if groups is not None:
        if early_stopping_rounds is not None:
            raise ValueError("Grouped CV does not support internal early stopping yet")
        groups = groups[mask.to_numpy()]

    if yc.nunique() < 2:
        raise ValueError("Need at least two classes for classification.")

    # Never estimate imputation statistics outside the CV pipeline.
    if impute_nan not in ("median", "mean", "drop", None):
        raise ValueError(f"impute_nan must be 'median', 'mean', 'drop', or None, got {impute_nan}")
    if impute_nan == "drop":
        mask_feat = Xc.notna().all(axis=1)
        Xc = Xc.loc[mask_feat]
        yc = yc.loc[mask_feat]
        if groups is not None:
            groups = groups[mask_feat.to_numpy()]

    # --- Label encoding ---
    le = LabelEncoder()
    y_fit = le.fit_transform(yc.values)
    n_classes = len(np.unique(y_fit))

    if scoring is None:
        scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"

    # --- Base estimator ---
    estimator = _make_classifier(model_type, random_state, n_jobs, regularization_strength)
    
    # Binary XGBoost derives scale_pos_weight from all provided labels.
    # Reject this option in grouped mode rather than leaking fold labels.
    if groups is not None and model_type.lower() == "xgboost" and balance_classes and n_classes == 2:
        raise ValueError("Grouped binary XGBoost requires balance_classes=False (fold-local weights not implemented)")
    # --- Apply imbalance handling (QSAR-specific for class balance) ---
    imbalance_params, imbalance_info = _calculate_imbalance_params(
        y_fit, model_type, balance_classes=balance_classes
    )
    if imbalance_params:
        estimator.set_params(**imbalance_params)
    
    # Fallback: apply class_weight='balanced' if no specific params but balance_classes=True
    if balance_classes and not imbalance_params and hasattr(estimator, "class_weight"):
        estimator.set_params(class_weight=class_weight)
        imbalance_info = f"{model_type}: class_weight='{class_weight}'"

    # RFE is fitted inside each CV fold; external target-informed RFE leaks.
    rfe_metadata = {}
    effective_rfe = bool(run_rfe and _supports_classification_rfe(model_type))
    if run_rfe and not effective_rfe:
        print(f"RFE unsupported for {model_type}; skipping.")
    if effective_rfe:
        if rfe_use_stability:
            raise ValueError("Stability RFE is not CV-safe yet; disable rfe_use_stability")
        from sklearn.feature_selection import RFE
        from sklearn.base import clone
        n_total = Xc.shape[1]
        rfe_min_feat = rfe_min_features if rfe_min_features is not None else min(10, n_total)
        rfe_max_feat = rfe_max_features if rfe_max_features is not None else n_total
        if not (1 <= rfe_min_feat <= rfe_max_feat <= n_total):
            raise ValueError("Invalid RFE feature bounds")
        rfe_target_n = max(rfe_min_feat, min(rfe_max_feat, int(n_total * 0.3)))
        rfe_selector = RFE(clone(estimator), step=rfe_step, n_features_to_select=rfe_target_n)
        rfe_metadata = {"min_features": rfe_min_feat, "max_features": rfe_max_feat, "target_n": rfe_target_n}

    # --- Build pipeline ---
    variance_threshold = 0.01
    steps = []
    if impute_nan in ("median", "mean"):
        from sklearn.impute import SimpleImputer
        steps.append(("imputer", SimpleImputer(strategy=impute_nan, keep_empty_features=True)))
    steps.append(("variance", VarianceThreshold(variance_threshold)))
    if effective_rfe:
        steps.append(("rfe", rfe_selector))
    model_input_features = selected_features.copy()
    if _needs_scaling_classification(model_type):
        scaler = StandardScaler()  # Fixed choice; no whole-dataset kurtosis inspection before CV
        steps.append(("scaler", scaler))
    else:
        scaler = None
    steps.append(("classifier", estimator))

    if use_smote:
        # Sampling must follow fold-fitted imputation, variance filtering and RFE.
        pipe = ImbPipeline(steps[:-1] + [("smote", SMOTE(random_state=random_state)), steps[-1]])
    else:
        pipe = Pipeline(steps)

    # --- Grid search or direct fit ---
    grid = _get_classification_param_grid(model_type)
    if groups is not None:
        cv_obj = _group_cv(cv, classification=True, random_state=random_state,
                           shuffle=cv_shuffle, repeats=cv_repeats)
        cv_folds = _group_folds(cv_obj, Xc, y_fit, groups)
        # The existing metrics require every class to be represented per fold.
        for train, valid in cv_folds:
            if len(np.unique(y_fit[train])) != n_classes or len(np.unique(y_fit[valid])) != n_classes:
                raise ValueError("Grouped classification CV requires all classes in every fold; reduce cv or review groups")
        if tune and grid:
            # The existing classifier evaluates nested searches, so verify that
            # another grouped CV can be run within each outer training fold.
            for train, _ in cv_folds:
                inner = _group_folds(cv_obj, Xc.iloc[train], y_fit[train], groups[train])
                for inner_train, inner_valid in inner:
                    if (len(np.unique(y_fit[train][inner_train])) != n_classes or
                            len(np.unique(y_fit[train][inner_valid])) != n_classes):
                        raise ValueError("Nested grouped classification CV requires all classes in every inner fold; reduce cv")
    elif cv_repeats > 1:
        from sklearn.model_selection import RepeatedStratifiedKFold
        cv_obj = RepeatedStratifiedKFold(n_splits=cv, n_repeats=cv_repeats, random_state=random_state)
    else:
        cv_obj = StratifiedKFold(n_splits=cv, shuffle=cv_shuffle, random_state=random_state)

    if tune and grid:
        param_grid = {f"classifier__{k}": v for k, v in grid.items()}
        pipe = GridSearchCV(
            pipe,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv_obj,
            n_jobs=n_jobs,
            verbose=(2 if verbose else 0),
        )

    # --- Fit model ---
    if model_type in {"xgboost", "lgbm"} and early_stopping_rounds is not None:
        X_train, X_val, y_train, y_val = train_test_split(
            Xc, y_fit, test_size=0.2, stratify=y_fit, random_state=random_state
        )
        try:
            pipe.fit(
                X_train,
                y_train,
                classifier__eval_set=[(X_val, y_val)],
                classifier__early_stopping_rounds=early_stopping_rounds,
                classifier__verbose=False,
            )
        except (TypeError, ValueError):
            pipe.fit(Xc, y_fit)
    elif groups is not None and tune and grid:
        # With explicit sklearn metadata routing disabled, groups are passed
        # directly to the search splitter; no groups reach the predictor.
        with sklearn.config_context(enable_metadata_routing=False):
            pipe.fit(Xc, y_fit, groups=groups)
    else:
        pipe.fit(Xc, y_fit)

    # --- Cross-validation metrics ---

    scoring_dict = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_weighted": "precision_weighted",
        "recall_weighted": "recall_weighted",
        "f1_weighted": "f1_weighted",
        "roc_auc": "roc_auc_ovr_weighted",
    }

    cv_kwargs = {"params": {"groups": groups}} if groups is not None and tune and grid else {}
    with (sklearn.config_context(enable_metadata_routing=False) if groups is not None else nullcontext()):
        cv_results = cross_validate(
            pipe,
            Xc,
            y_fit,
            cv=cv_folds if groups is not None else cv_obj,
            scoring=scoring_dict,
            n_jobs=n_jobs,
            return_train_score=True,
            return_estimator=True,
            verbose=0,
            pre_dispatch="2*n_jobs",
            error_score="raise",
            **cv_kwargs,
        )

    summary = pd.DataFrame({
        "Metric": list(scoring_dict.keys()),
        "Test_Mean": [cv_results[f"test_{m}"].mean() for m in scoring_dict],
        "Test_Std": [cv_results[f"test_{m}"].std() for m in scoring_dict],
        "Train_Mean": [cv_results[f"train_{m}"].mean() for m in scoring_dict],
        "Overfit_Gap": [cv_results[f"train_{m}"].mean() - cv_results[f"test_{m}"].mean() for m in scoring_dict],
    })

    training_time = time.time() - start_time
    fitted_model = pipe.best_estimator_ if hasattr(pipe, "best_estimator_") else pipe
    fitted_model.label_encoder = le
    fitted_model.classes_original_ = le.classes_
    fitted_pipeline = fitted_model

    variance_step = (
        fitted_pipeline.named_steps.get("variance")
        if hasattr(fitted_pipeline, "named_steps")
        else None
    )
    if variance_step is not None and hasattr(variance_step, "get_support"):
        variance_support = variance_step.get_support()
        selected_features = list(np.array(selected_features)[variance_support])
    if effective_rfe:
        rfe_support = fitted_pipeline.named_steps["rfe"].get_support()
        selected_features = list(np.array(selected_features)[rfe_support])

    y_pred = fitted_model.predict(Xc)
    performance = {
        "accuracy": float(sklearn.metrics.accuracy_score(y_fit, y_pred)),
        "balanced_accuracy": float(
            sklearn.metrics.balanced_accuracy_score(y_fit, y_pred)
        ),
        "precision_weighted": float(
            sklearn.metrics.precision_score(
                y_fit, y_pred, average="weighted", zero_division=0
            )
        ),
        "recall_weighted": float(
            sklearn.metrics.recall_score(
                y_fit, y_pred, average="weighted", zero_division=0
            )
        ),
        "f1_weighted": float(
            sklearn.metrics.f1_score(
                y_fit, y_pred, average="weighted", zero_division=0
            )
        ),
    }

    # --- Intentar agregar métricas por clase (QSAR enhancement) ---
    try:
        precision_per_class = sklearn.metrics.precision_score(
            y_fit, y_pred, average=None, zero_division=0
        )
        recall_per_class = sklearn.metrics.recall_score(
            y_fit, y_pred, average=None, zero_division=0
        )
        f1_per_class = sklearn.metrics.f1_score(
            y_fit, y_pred, average=None, zero_division=0
        )
        performance["precision_per_class"] = [float(p) for p in precision_per_class]
        performance["recall_per_class"] = [float(r) for r in recall_per_class]
        performance["f1_per_class"] = [float(f) for f in f1_per_class]
    except Exception:
        pass  # Fallback: mantener solo métricas agregadas si algo falla

    if hasattr(fitted_model, "predict_proba"):
        y_proba = fitted_model.predict_proba(Xc)
        if n_classes == 2:
            performance["roc_auc"] = float(
                sklearn.metrics.roc_auc_score(y_fit, y_proba[:, 1])
            )
        else:
            performance["roc_auc"] = float(
                sklearn.metrics.roc_auc_score(
                    y_fit, y_proba, multi_class="ovr", average="weighted"
                )
            )
    else:
        performance["roc_auc"] = None
    print(f"\n=== Training Summary ({model_type.upper()}) ===")
    print(f"CV folds: {cv} | Time: {training_time:.2f}s")
    print(f"Features used: {Xc.shape[1]}")
    print(f"Samples: {Xc.shape[0]} | Classes: {n_classes}")
    print(f"Class balance: {imbalance_info}")
    if use_smote:
        print("Oversampling: SMOTE applied in pipeline")
    print(f"Mean Accuracy: {summary.loc[summary['Metric']=='accuracy','Test_Mean'].values[0]:.4f}")
    print(f"Weighted F1: {summary.loc[summary['Metric']=='f1_weighted','Test_Mean'].values[0]:.4f}")
    print(f"ROC-AUC: {summary.loc[summary['Metric']=='roc_auc','Test_Mean'].values[0]:.4f}")

    artifact = {
        "model": fitted_model,
        "model_type": model_type,
        "hyperparameters": fitted_model.get_params(),
        "task": "classification",
        "features": {
            "original_features": original_features,
            "input_features_required_by_pipeline": model_input_features,
            "selected_features": selected_features,
            "n_original": len(original_features),
            "n_input": len(model_input_features),
            "n_selected": len(selected_features),
            "feature_reduction_method": "rfe" if run_rfe else "variance",
        },
        "input_features_required_by_pipeline": model_input_features,
        "selected_features": selected_features,
        "feature_selection": {
            "used": bool(run_rfe),
            "method": "RFE" if run_rfe else None,
            "estimator": None,
            "step": 0.1 if run_rfe else None,
            "min_features": rfe_metadata.get("min_features") if run_rfe else None,
            "max_features": rfe_metadata.get("max_features") if run_rfe else None,
            "target_n": rfe_metadata.get("target_n") if run_rfe else None,
            "stability_bootstrap": bool(rfe_use_stability) if run_rfe else None,
        },
        "preprocessing": {
            "variance_threshold": variance_threshold,
            "scaler": None if scaler is None else type(scaler).__name__,
            "target_transform": None,
            "use_smote": bool(use_smote),
            "impute_nan": impute_nan,
        },
        "training": {
            "cv_type": type(cv_obj).__name__,
            "cv_params": _extract_cv_params(cv_obj),
            "cv_repeats": cv_repeats,
            "scoring": scoring,
            "random_state": random_state,
            "n_samples": int(Xc.shape[0]),
            "n_features_used": int(len(selected_features)),
            "early_stopping_rounds": early_stopping_rounds,
            "regularization_strength": regularization_strength,
            "training_time": training_time,
            "training_datetime": datetime.now(),
            "balance_classes": bool(balance_classes),
            "class_weight": class_weight,
        },
        "tuning": {
            "used": bool(tune and grid),
            "search_type": "grid" if (tune and grid) else None,
            "n_iter": None,
            "param_grid": param_grid if tune and grid else {},
            "best_score": getattr(pipe, "best_score_", None),
            "best_params": getattr(pipe, "best_params_", None),
        },
        "performance": performance,
        "performance_scope": "training_resubstitution",  # NOT external predictivity
        "performance_warning": "In-sample metrics; use an untouched holdout or outer CV for generalization.",
        "label_encoder": le,
        "cv_summary": summary,
        "cv_details": cv_results,
    }

    if groups is not None:
        artifact["training"]["n_groups"] = int(pd.Series(groups).nunique())
        artifact["fold_indices"] = cv_folds
    return artifact


def refine_classification_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str,
    X_train: pd.DataFrame | None = None,
    y_train: pd.Series | None = None,
    cv: int = 5,
    scoring: str | None = None,
    n_jobs: int = -1,
    random_state: int = 42,
    verbose: bool = True,
    search_type: str = "grid",
    n_iter: int = 20,
) -> Dict[str, Any]:
    """
    Refine/tune hyperparameters of an already-trained classification model.
    
    Use this after you've identified your best model to explore a finer grid
    of hyperparameters using GridSearchCV or RandomizedSearchCV.
    
    Args:
        X: Full feature matrix (or training features if X_train provided)
        y: Full target vector (or training target if y_train provided)
        model_type: Model type ('xgboost', 'lgbm', 'random_forest', etc.)
        X_train: Optional separate training features (for hold-out test set)
        y_train: Optional separate training target
        cv: Number of CV folds
        scoring: Scoring metric ('roc_auc', 'accuracy', etc.)
        n_jobs: Number of parallel jobs
        random_state: Random seed
        verbose: Print progress
        search_type: 'grid' or 'random'
        n_iter: Number of iterations for RandomizedSearchCV
    
    Returns:
        Dictionary with keys:
            - 'model': Fitted model with best hyperparameters
            - 'best_params': Best hyperparameters found
            - 'best_score': Best cross-validation score
            - 'grid_results': Full GridSearchCV results
            - 'cv_scores': Cross-validation scores
            
    Example:
        >>> best_model = trained_models['lgbm']
        >>> refinement = refine_classification_model(
        ...     X=X_train, y=y_train, model_type='lgbm',
        ...     cv=5, search_type='grid'
        ... )
        >>> print(f"Best params: {refinement['best_params']}")
        >>> print(f"Best score: {refinement['best_score']:.4f}")
    """
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate
    
    if verbose:
        print("=" * 70)
        print(f"HYPERPARAMETER REFINEMENT - {model_type.upper()}")
        print("=" * 70)
    
    # Use provided train/test split, or use full data
    if X_train is not None and y_train is not None:
        X_tune = X_train
        y_tune = y_train
        if verbose:
            print(f"Using provided training set: {X_tune.shape}")
    else:
        X_tune = X
        y_tune = y
        if verbose:
            print(f"Using full dataset for tuning: {X_tune.shape}")
    
    # Clean target
    y_tune = pd.Series(y_tune)
    mask = y_tune.notna()
    X_tune = X_tune.loc[mask]
    y_tune = y_tune.loc[mask]
    
    # Encode labels
    le = LabelEncoder()
    y_fit = le.fit_transform(y_tune)
    n_classes = len(np.unique(y_fit))
    
    # Determine scoring if not provided
    if scoring is None:
        scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"
    
    if verbose:
        print(f"Classes: {n_classes} | Scoring: {scoring}")
        print(f"Search type: {search_type.upper()}")
    
    # Create base estimator
    base_model = _make_classifier(model_type, random_state, n_jobs)
    
    # Get parameter grid
    param_grid = _get_classification_param_grid(model_type)
    
    if not param_grid:
        if verbose:
            print(f"⚠ No tuning parameters available for {model_type}")
        return {
            "model": base_model,
            "best_params": {},
            "best_score": None,
            "grid_results": None,
            "cv_scores": None,
        }
    
    # Set up CV strategy
    cv_obj = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    if verbose:
        print(f"Parameter grid size: {np.prod([len(v) for v in param_grid.values()])}")
        print()
    
    # Run search
    if search_type.lower() == "grid":
        searcher = GridSearchCV(
            base_model,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv_obj,
            n_jobs=n_jobs,
            verbose=(2 if verbose else 0),
        )
    else:  # random search
        searcher = RandomizedSearchCV(
            base_model,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv_obj,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=(2 if verbose else 0),
        )
    
    # Fit
    if verbose:
        print(f"Fitting {search_type} search...")
    searcher.fit(X_tune, y_fit)
    
    # Get results
    best_model = searcher.best_estimator_
    best_params = searcher.best_params_
    best_score = searcher.best_score_
    
    if verbose:
        print()
        print("=" * 70)
        print(f"REFINEMENT RESULTS - {model_type.upper()}")
        print("=" * 70)
        print(f"✓ Best CV Score: {best_score:.4f}")
        print("✓ Best Hyperparameters:")
        for param, value in sorted(best_params.items()):
            print(f"  - {param}: {value}")
    
    # Cross-validate the refined model
    scoring_dict = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_weighted": "precision_weighted",
        "recall_weighted": "recall_weighted",
        "f1_weighted": "f1_weighted",
        "roc_auc": "roc_auc_ovr_weighted",
    }
    
    cv_results = cross_validate(
        best_model,
        X_tune,
        y_fit,
        cv=cv_obj,
        scoring=scoring_dict,
        n_jobs=n_jobs,
    )
    
    if verbose:
        print()
        print("Full CV Scores:")
        for metric, scores in cv_results.items():
            if metric.startswith("test_"):
                metric_name = metric.replace("test_", "")
                print(f"  {metric_name}: {scores.mean():.4f} ± {scores.std():.4f}")
        print("=" * 70)
    
    return {
        "model": best_model,
        "best_params": best_params,
        "best_score": best_score,
        "grid_results": searcher.cv_results_,
        "cv_scores": cv_results,
        "search_type": search_type,
        "n_candidates": len(searcher.cv_results_["params"]) if hasattr(searcher, "cv_results_") else None,
    }


def refine_pretrained_model(
    pretrained_model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    scoring: str | None = None,
    n_jobs: int = -1,
    random_state: int = 42,
    verbose: bool = True,
    search_type: str = "random",
    n_iter: int = 20,
) -> Dict[str, Any]:
    """
    Refine/tune hyperparameters of a PRETRAINED classification model using GridSearchCV or RandomizedSearchCV.
    
    This is faster than refine_classification_model() because it starts from an already-fitted model
    instead of creating a new one. Use this when you already have a trained model and just want to
    optimize its hyperparameters.
    
    Args:
        pretrained_model: Already-trained sklearn-compatible classifier (e.g., from Pipeline)
        X: Feature matrix for tuning
        y: Target vector for tuning
        cv: Number of CV folds
        scoring: Scoring metric ('roc_auc', 'accuracy', etc.)
        n_jobs: Number of parallel jobs
        random_state: Random seed
        verbose: Print progress
        search_type: 'grid' or 'random'
        n_iter: Number of iterations for RandomizedSearchCV
    
    Returns:
        Dictionary with keys:
            - 'model': Best fitted model with refined hyperparameters
            - 'best_params': Best hyperparameters found
            - 'best_score': Best cross-validation score
            - 'cv_scores': Cross-validation scores
            - 'improvement': Percentage improvement over original model
            
    Example:
        >>> # After training and identifying best_model
        >>> refinement = refine_pretrained_model(
        ...     pretrained_model=best_model,
        ...     X=X_train,
        ...     y=y_train,
        ...     search_type="random",
        ...     n_iter=20,
        ... )
        >>> refined_model = refinement["model"]
    """
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate
    
    if verbose:
        print("=" * 70)
        print("TUNING PRETRAINED MODEL")
        print("=" * 70)
    
    # Clean data
    y = pd.Series(y)
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]
    
    # Encode labels
    le = LabelEncoder()
    y_fit = le.fit_transform(y)
    n_classes = len(np.unique(y_fit))
    
    # Determine scoring
    if scoring is None:
        scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"
    
    if verbose:
        print(f"Data shape: {X.shape}")
        print(f"Classes: {n_classes} | Scoring: {scoring}")
        msg = f"Search type: {search_type.upper()} (n_iter={n_iter})" if search_type == "random" else "Search type: GRID"
        print(msg)
    
    # Get current model parameters
    current_params = pretrained_model.get_params()
    if verbose:
        print(f"Current model: {type(pretrained_model).__name__}")
        print(f"Current params: {len(current_params)} total parameters")
    
    # Extract base estimator params that can be tuned
    # For Pipeline, we need to get params from the final estimator
    base_model_name = None
    if hasattr(pretrained_model, "named_steps"):
        # Pipeline - get the last step
        steps = list(pretrained_model.named_steps.keys())
        base_model_name = steps[-1]
        base_model = pretrained_model.named_steps[base_model_name]
        if verbose:
            print(f"Pipeline detected. Base model: {base_model_name}")
    else:
        # Single estimator
        base_model = pretrained_model
        base_model_name = type(base_model).__name__.lower()
    
    # Detect model type to get parameter grid
    model_type_map = {
        "xgbclassifier": "xgboost",
        "lgbmclassifier": "lgbm",
        "catboostclassifier": "catboost",
        "randomforestclassifier": "random_forest",
        "extratreesclassifier": "extra_trees",
        "gradientboostingclassifier": "gradient_boosting",
        "decisiontreeclassifier": "decision_tree",
        "logisticregression": "logistic",
        "svc": "svc",
        "kneighborsclassifier": "knn",
        "mlpclassifier": "mlp",
        "lda": "lda",
        "qda": "qda",
        "ridgeclassifier": "ridge",
        "histgradientboostingclassifier": "hist_gradient_boosting",
    }
    
    model_type = model_type_map.get(base_model_name.lower(), None)
    if model_type is None:
        if verbose:
            print(f"⚠ Could not auto-detect model type: {base_model_name}")
            print("Using empty parameter grid - please specify model_type explicitly")
        param_grid = {}
    else:
        if verbose:
            print(f"Detected model type: {model_type}")
        param_grid = _get_classification_param_grid(model_type)
    
    if not param_grid:
        if verbose:
            print("⚠ No tuning parameters available for this model type")
        return {
            "model": pretrained_model,
            "best_params": {},
            "best_score": None,
            "cv_scores": None,
            "improvement": 0.0,
        }
    
    # Set up CV
    cv_obj = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    if verbose:
        print(f"Parameter grid: {len(param_grid)} parameters")
        n_combinations = np.prod([len(v) for v in param_grid.values()])
        print(f"Total combinations: {n_combinations:,}")
        print()
    
    # Get baseline score of current model
    baseline_scores = cross_validate(
        pretrained_model,
        X,
        y_fit,
        cv=cv_obj,
        scoring=scoring,
    )
    baseline_score = baseline_scores["test_score"].mean()
    if verbose:
        print(f"Current model baseline score: {baseline_score:.4f}")
        print(f"Running {search_type.upper()} search...")
        print()
    
    # Prepare param grid with pipeline prefix if needed
    if hasattr(pretrained_model, "named_steps"):
        param_grid = {f"{base_model_name}__{k}": v for k, v in param_grid.items()}
    
    # Run search
    if search_type.lower() == "grid":
        searcher = GridSearchCV(
            pretrained_model,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv_obj,
            n_jobs=n_jobs,
            verbose=(2 if verbose else 0),
        )
    else:  # random
        searcher = RandomizedSearchCV(
            pretrained_model,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv_obj,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=(2 if verbose else 0),
        )
    
    # Fit
    searcher.fit(X, y_fit)
    
    # Results
    best_model = searcher.best_estimator_
    best_params = searcher.best_params_
    best_score = searcher.best_score_
    improvement = ((best_score - baseline_score) / baseline_score) * 100
    
    if verbose:
        print()
        print("=" * 70)
        print("TUNING RESULTS")
        print("=" * 70)
        print(f"Baseline score:     {baseline_score:.4f}")
        print(f"Best score found:   {best_score:.4f}")
        print(f"Improvement:        {improvement:+.2f}%")
        if best_params:
            print("\nBest Hyperparameters:")
            for param, value in sorted(best_params.items()):
                print(f"  - {param}: {value}")
        print("=" * 70)
    
    # Full CV scores
    scoring_dict = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_weighted": "precision_weighted",
        "recall_weighted": "recall_weighted",
        "f1_weighted": "f1_weighted",
        "roc_auc": "roc_auc_ovr_weighted",
    }
    
    cv_results = cross_validate(
        best_model,
        X,
        y_fit,
        cv=cv_obj,
        scoring=scoring_dict,
        n_jobs=n_jobs,
    )
    
    return {
        "model": best_model,
        "best_params": best_params,
        "best_score": best_score,
        "baseline_score": baseline_score,
        "improvement": improvement,
        "cv_scores": cv_results,
        "search_type": search_type,
        "n_candidates": len(searcher.cv_results_["params"]) if hasattr(searcher, "cv_results_") else None,
    }


# =============================================================================
# Nested cross-validation and ensemble methods
# =============================================================================


def nested_cv_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",
    task: str = "regression",
    cv_outer: int = 5,
    cv_inner: int = 3,
    groups: Any = None,
    scoring: Optional[str] = None,
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Perform nested cross-validation for unbiased model evaluation.

    Uses an outer CV loop for evaluation and inner CV loop for hyperparameter
    tuning. Prevents optimistic bias from hyperparameter selection by keeping
    test folds completely separate from tuning.

    Args:
        X: Feature matrix
        y: Target vector
        model_type: Model class - "xgboost", "lgbm", "random_forest", "svm", "lasso", etc.
        task: Problem type - "regression" or "classification"
        cv_outer: Number of outer CV folds (for evaluation)
        cv_inner: Number of inner CV folds (for hyperparameter tuning)
        scoring: Metric name ("r2", "rmse", "mae" for regression; "accuracy", "f1", "roc_auc" for classification)
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 uses all cores)
        verbose: If True, print per-fold results

    Returns:
        Dictionary with keys:
        - fold_scores: List of test scores for each outer fold
        - mean_score: Mean test score across folds
        - std_score: Std dev of test scores
        - fold_params: List of best params found in each fold
        - task: Problem type
        - model_type: Model type used
        - cv_outer: Number of outer folds
        - cv_inner: Number of inner folds

    Raises:
        ValueError: If model_type is not supported or cv_outer/cv_inner are invalid

    Example:
        >>> from pharmatoxai.training import nested_cv_evaluate
        >>> results = nested_cv_evaluate(
        ...     X, y, model_type='xgboost', task='regression',
        ...     cv_outer=5, cv_inner=3
        ... )
        >>> print(f"Mean R²: {results['mean_score']:.4f} ± {results['std_score']:.4f}")
    """
    from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold

    if cv_outer < 2 or cv_inner < 2:
        raise ValueError("cv_outer and cv_inner must be >= 2")

    if task not in ["regression", "classification"]:
        raise ValueError("task must be 'regression' or 'classification'")

    groups_arr = _validated_groups(X, groups, y)

    # Prepare outer CV splitter
    if groups_arr is not None:
        if task == "regression":
            outer_cv = GroupKFold(n_splits=cv_outer)
        else:
            outer_cv = StratifiedGroupKFold(n_splits=cv_outer, shuffle=True, random_state=random_state)
    elif task == "regression":
        outer_cv = KFold(n_splits=cv_outer, shuffle=True, random_state=random_state)
    else:
        outer_cv = StratifiedKFold(n_splits=cv_outer, shuffle=True, random_state=random_state)

    fold_scores = []
    fold_params = []

    X_array = np.asarray(X)
    y_array = np.asarray(y).ravel()

    outer_splits = (
        outer_cv.split(X_array, y_array, groups_arr)
        if groups_arr is not None
        else outer_cv.split(X_array, y_array)
    )

    for fold_idx, (train_idx, test_idx) in enumerate(outer_splits):
        X_train_fold = X_array[train_idx]
        y_train_fold = y_array[train_idx]
        X_test_fold = X_array[test_idx]
        y_test_fold = y_array[test_idx]
        groups_train_fold = groups_arr.iloc[train_idx] if groups_arr is not None else None

        # Inner CV for hyperparameter tuning
        result = train_qsar_model(
            X=X_train_fold,
            y=y_train_fold,
            model_type=model_type,
            task=task,
            tune=True,
            cv=cv_inner,
            groups=groups_train_fold,
            scoring=scoring,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        best_model = result["model"]

        # Evaluate on outer test fold
        y_pred = best_model.predict(X_test_fold)

        if task == "regression":
            score = float(sklearn.metrics.r2_score(y_test_fold, y_pred))
        else:
            score = float(sklearn.metrics.accuracy_score(y_test_fold, y_pred))

        fold_scores.append(score)
        fold_params.append(result.get("best_params", {}))

        if verbose:
            print(
                f"Fold {fold_idx + 1}/{cv_outer}: "
                f"Test {'R²' if task == 'regression' else 'Accuracy'} = {score:.4f}"
            )

    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores))

    if verbose:
        print(f"\n{'='*70}")
        print(f"NESTED CV RESULTS ({task.upper()})")
        print(f"{'='*70}")
        print(f"Mean Score: {mean_score:.4f} ± {std_score:.4f}")
        print(f"Min Score:  {np.min(fold_scores):.4f}")
        print(f"Max Score:  {np.max(fold_scores):.4f}")
        print(f"{'='*70}\n")

    return {
        "fold_scores": fold_scores,
        "mean_score": mean_score,
        "std_score": std_score,
        "fold_params": fold_params,
        "task": task,
        "model_type": model_type,
        "cv_outer": cv_outer,
        "cv_inner": cv_inner,
    }


def build_ensemble_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_types: Optional[List[str]] = None,
    task: str = "regression",
    weights: Optional[List[float]] = None,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """
    Build a simple ensemble by averaging predictions from multiple models.

    Trains multiple model types on the same data and combines their predictions
    via weighted averaging. Useful for improving robustness and generalization.

    Args:
        X: Feature matrix
        y: Target vector
        model_types: List of model types to ensemble. If None, uses ["xgboost", "lgbm", "random_forest"]
        task: Problem type - "regression" or "classification"
        weights: Weights for averaging predictions. If None, uses equal weights.
                 Must sum to 1.0 or will be normalized.
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 uses all cores)

    Returns:
        Dictionary with keys:
        - models: List of fitted individual models
        - model_types: Types of models in ensemble
        - weights: Weights used for averaging
        - task: Problem type
        - n_models: Number of models in ensemble

    Raises:
        ValueError: If model_types is empty or weights don't match n_models

    Example:
        >>> from pharmatoxai.training import build_ensemble_model
        >>> ensemble = build_ensemble_model(
        ...     X_train, y_train,
        ...     model_types=["xgboost", "lgbm"],
        ...     task="regression"
        ... )
        >>> models = ensemble["models"]
        >>> preds = [m.predict(X_test) for m in models]
        >>> ensemble_pred = np.average(preds, axis=0, weights=ensemble["weights"])
    """
    if model_types is None:
        model_types = ["xgboost", "lgbm", "random_forest"]

    if len(model_types) == 0:
        raise ValueError("model_types must not be empty")

    if weights is None:
        weights = [1.0 / len(model_types)] * len(model_types)
    else:
        if len(weights) != len(model_types):
            raise ValueError(
                f"weights must match model_types length: {len(weights)} vs {len(model_types)}"
            )
        # Normalize weights
        weight_sum = sum(weights)
        weights = [w / weight_sum for w in weights]

    models = []
    for model_type in model_types:
        result = train_qsar_model(
            X=X,
            y=y,
            model_type=model_type,
            task=task,
            tune=False,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        models.append(result["model"])

    return {
        "models": models,
        "model_types": model_types,
        "weights": weights,
        "task": task,
        "n_models": len(models),
    }


def suggest_hyperparameters_from_cv(
    cv_results: Dict[str, Any],
    percentile: float = 75.0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Extract and analyze hyperparameter importance from cross-validation results.

    Suggests promising hyperparameter ranges based on CV performance patterns.
    Identifies which parameters most influence model performance and recommends
    values that tend to yield higher scores.

    Args:
        cv_results: Dictionary from GridSearchCV.cv_results_ or train_qsar_model() result
        percentile: Top percentile of scores to analyze for parameter suggestions
        verbose: If True, print analysis and suggestions

    Returns:
        Dictionary with keys:
        - suggested_params: Most common params in top percentile of scores
        - param_importance: Impact of each parameter on mean score
        - best_score: Best observed CV score
        - param_importance_rank: Ranked parameters by impact
        - recommendations: Human-readable suggestions

    Example:
        >>> from pharmatoxai.training import suggest_hyperparameters_from_cv
        >>> suggestions = suggest_hyperparameters_from_cv(
        ...     grid_search.cv_results_, percentile=75.0
        ... )
        >>> print(suggestions['recommendations'])
    """
    if not isinstance(cv_results, dict):
        raise ValueError("cv_results must be a dictionary")

    if "mean_test_score" not in cv_results:
        raise ValueError("cv_results must contain 'mean_test_score' key")

    mean_scores = cv_results["mean_test_score"]
    best_score = float(np.max(mean_scores))
    score_threshold = np.percentile(mean_scores, percentile)

    top_mask = mean_scores >= score_threshold
    top_scores = mean_scores[top_mask]

    param_importance = {}

    if "params" in cv_results:
        top_params = [cv_results["params"][i] for i in np.where(top_mask)[0]]

        all_param_names = set()
        for param_dict in top_params:
            all_param_names.update(param_dict.keys())

        for param_name in all_param_names:
            param_values = []
            param_scores = []

            for i, param_dict in enumerate(cv_results["params"]):
                if param_name in param_dict:
                    param_values.append(param_dict[param_name])
                    param_scores.append(mean_scores[i])

            if len(set(param_values)) > 1:
                try:
                    unique_values = sorted(set(param_values))
                    param_numeric = np.array(
                        [unique_values.index(v) for v in param_values]
                    )
                    correlation = float(
                        np.abs(np.corrcoef(param_numeric, param_scores)[0, 1])
                    )
                except (ValueError, TypeError):
                    correlation = 0.0

                param_importance[param_name] = correlation

    param_importance_rank = sorted(
        param_importance.items(), key=lambda x: x[1], reverse=True
    )

    suggested_params = {}
    if "params" in cv_results:
        for param_dict in top_params:
            for key, value in param_dict.items():
                if key not in suggested_params:
                    suggested_params[key] = []
                suggested_params[key].append(value)

        for key in suggested_params:
            counter = {}
            for val in suggested_params[key]:
                counter[val] = counter.get(val, 0) + 1
            most_common = max(counter.items(), key=lambda x: x[1])[0]
            suggested_params[key] = most_common

    recommendations = []
    recommendations.append(f"Best CV Score: {best_score:.4f}")
    recommendations.append("\nParameter Importance Ranking:")

    for param_name, importance in param_importance_rank[:5]:
        recommendations.append(f"  {param_name:20s}: {importance:.3f}")

    if suggested_params:
        recommendations.append("\nSuggested Parameters:")
        for param_name, value in suggested_params.items():
            recommendations.append(f"  {param_name:20s}: {value}")

    if verbose:
        print(f"\n{'='*70}")
        print("HYPERPARAMETER SUGGESTIONS FROM CV")
        print(f"{'='*70}")
        for line in recommendations:
            print(line)
        print(f"{'='*70}\n")

    return {
        "suggested_params": suggested_params,
        "param_importance": param_importance,
        "param_importance_rank": param_importance_rank,
        "top_scores": top_scores,
        "best_score": best_score,
        "score_threshold": float(score_threshold),
        "n_top_folds": int(np.sum(top_mask)),
        "recommendations": "\n".join(recommendations),
    }


def validate_qsar_external_cv(
    estimator,
    X,
    y,
    *,
    cv=5,
    groups=None,
    scoring=None,
    random_state=42,
    n_jobs=1,
    return_estimator=False,
):
    """Evaluate an entire QSAR modeling procedure using *outer* cross-validation.

    IMPORTANT: Supply an unfitted sklearn estimator/Pipeline or GridSearchCV.
    All descriptor selection, imputation, scaling, SMOTE and hyperparameter
    search must be inside that estimator. Fitting any such operation on the
    full dataset before this call introduces data leakage.

    When estimator is GridSearchCV/RandomizedSearchCV, each outer training
    fold independently performs its inner search (nested CV). With groups,
    a group-aware outer splitter and, for nested searches, group-aware
    inner splitting is enforced for direct search estimators (integer/None cv
    is converted to grouped CV). Nested searches wrapped inside other estimators
    are not automatically routed.

    Guidance:
        OECD QSAR Validation Guidance, Series on Testing and Assessment 69.
        https://doi.org/10.1787/9789264085442-en
        scikit-learn nested CV:
        https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html

    Returns the sklearn cross_validate dictionary plus fold indices and
    summary statistics. Scores represent held-out outer-fold predictions,
    not resubstitution performance.
    """
    from sklearn.base import clone
    from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
    from sklearn.utils.multiclass import type_of_target
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

    if not hasattr(estimator, "fit") or not hasattr(estimator, "get_params"):
        raise TypeError("estimator must be an sklearn-compatible estimator")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows")
    groups = _validated_groups(X, groups, y)
    if isinstance(cv, int):
        if cv < 2:
            raise ValueError("cv must be at least 2")
        if groups is not None:
            from sklearn.model_selection import GroupKFold
            cv = GroupKFold(n_splits=cv)
        elif type_of_target(y) in {"binary", "multiclass"}:
            cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        else:
            cv = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    elif not hasattr(cv, "split"):
        raise TypeError("cv must be an integer or a cross-validation splitter")

    folds = _group_folds(cv, X, y, groups) if groups is not None else list(cv.split(X, y))
    if not folds:
        raise ValueError("No validation folds generated")
    fit_kwargs = {}
    if groups is not None and isinstance(estimator, (GridSearchCV, RandomizedSearchCV)):
        estimator = clone(estimator)
        inner_cv = _group_cv(
            5 if estimator.cv is None else estimator.cv,
            classification=type_of_target(y) in {"binary", "multiclass"},
            random_state=random_state,
        )
        estimator.set_params(cv=inner_cv)
        # cross_validate slices this array to each outer training fold.
        fit_kwargs["params"] = {"groups": groups}
    elif groups is not None and any(isinstance(value, (GridSearchCV, RandomizedSearchCV))
                                    for value in estimator.get_params(deep=True).values()):
        raise ValueError("Pass the hyperparameter search as the top-level estimator for grouped nested CV")
    if scoring is None:
        scoring = (
            "balanced_accuracy"
            if type_of_target(y) in {"binary", "multiclass"}
            else "neg_root_mean_squared_error"
        )

    # Passing explicit indices ensures the returned scores correspond to
    # the exact recorded outer folds, even for random CV splitters.
    with (sklearn.config_context(enable_metadata_routing=False) if groups is not None else nullcontext()):
        result = cross_validate(
            clone(estimator),
            X,
            y,
            cv=folds,
            scoring=scoring,
            n_jobs=n_jobs,
            return_estimator=return_estimator,
            error_score="raise",
            **fit_kwargs,
        )
    scores = {
        k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
        for k, v in result.items()
        if k.startswith("test_")
    }
    return {
        "cv_results": result,
        "fold_indices": folds,
        "summary": scores,
        "evaluation_scope": "outer_cross_validation",
    }
