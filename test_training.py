"""
Tests for src/training.py module.

Validates model training, cross-validation, and hyperparameter search functionality.
"""

import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from src.training import get_model, get_default_param_grid, train_model


def test_get_model_mlr():
    """Test get_model returns LinearRegression for mlr."""
    model = get_model("mlr")
    assert isinstance(model, LinearRegression)
    print("✓ test_get_model_mlr passed")


def test_get_model_svr():
    """Test get_model returns SVR for svr."""
    model = get_model("svr")
    assert isinstance(model, SVR)
    print("✓ test_get_model_svr passed")


def test_get_model_xgb():
    """Test get_model returns XGBRegressor for xgb."""
    model = get_model("xgb")
    assert isinstance(model, XGBRegressor)
    print("✓ test_get_model_xgb passed")


def test_get_model_lgbm():
    """Test get_model returns LGBMRegressor for lgbm."""
    model = get_model("lgbm")
    assert isinstance(model, LGBMRegressor)
    print("✓ test_get_model_lgbm passed")


def test_get_model_with_random_state():
    """Test get_model respects random_state for applicable models."""
    model_xgb = get_model("xgb", random_state=42)
    assert hasattr(model_xgb, 'random_state')
    assert model_xgb.random_state == 42
    
    model_lgbm = get_model("lgbm", random_state=42)
    assert hasattr(model_lgbm, 'random_state')
    assert model_lgbm.random_state == 42
    print("✓ test_get_model_with_random_state passed")


def test_get_model_invalid():
    """Test get_model raises ValueError for invalid model_name."""
    try:
        get_model("invalid_model")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "Unsupported model_name" in str(e)
        print("✓ test_get_model_invalid passed")


def test_get_default_param_grid_mlr():
    """Test get_default_param_grid returns empty dict for mlr."""
    grid = get_default_param_grid("mlr")
    assert isinstance(grid, dict)
    assert len(grid) == 0
    print("✓ test_get_default_param_grid_mlr passed")


def test_get_default_param_grid_svr():
    """Test get_default_param_grid returns valid grid for svr."""
    grid = get_default_param_grid("svr")
    assert isinstance(grid, dict)
    assert "C" in grid
    assert "kernel" in grid
    assert "epsilon" in grid
    assert len(grid["C"]) > 0
    print("✓ test_get_default_param_grid_svr passed")


def test_get_default_param_grid_xgb():
    """Test get_default_param_grid returns valid grid for xgb."""
    grid = get_default_param_grid("xgb")
    assert isinstance(grid, dict)
    assert "n_estimators" in grid
    assert "max_depth" in grid
    assert "learning_rate" in grid
    print("✓ test_get_default_param_grid_xgb passed")


def test_get_default_param_grid_lgbm():
    """Test get_default_param_grid returns valid grid for lgbm."""
    grid = get_default_param_grid("lgbm")
    assert isinstance(grid, dict)
    assert "n_estimators" in grid
    assert "max_depth" in grid
    assert "learning_rate" in grid
    assert "num_leaves" in grid
    print("✓ test_get_default_param_grid_lgbm passed")


def test_get_default_param_grid_invalid():
    """Test get_default_param_grid raises ValueError for invalid model_name."""
    try:
        get_default_param_grid("invalid_model")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "Unsupported model_name" in str(e)
        print("✓ test_get_default_param_grid_invalid passed")


def test_train_model_mlr_with_grid():
    """Test train_model with mlr and GridSearchCV."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result = train_model(X, y, "mlr", use_grid=True, random_state=42)
    
    assert "model" in result
    assert "cv_results" in result
    assert "best_params" in result
    assert isinstance(result["model"], LinearRegression)
    print("✓ test_train_model_mlr_with_grid passed")


def test_train_model_mlr_without_grid():
    """Test train_model with mlr without GridSearchCV."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result = train_model(X, y, "mlr", use_grid=False, random_state=42)
    
    assert "model" in result
    assert "cv_results" in result
    assert "best_params" in result
    assert isinstance(result["model"], LinearRegression)
    assert result["cv_results"] is None
    assert result["best_params"] is None
    print("✓ test_train_model_mlr_without_grid passed")


def test_train_model_svr_with_custom_grid():
    """Test train_model with svr and custom parameter grid."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    custom_grid = {"C": [1.0], "kernel": ["linear"]}
    result = train_model(X, y, "svr", param_grid=custom_grid, use_grid=True, random_state=42)
    
    assert "model" in result
    assert isinstance(result["model"], SVR)
    assert result["best_params"] is not None
    assert result["best_params"]["C"] == 1.0
    assert result["best_params"]["kernel"] == "linear"
    print("✓ test_train_model_svr_with_custom_grid passed")


def test_train_model_xgb_with_default_grid():
    """Test train_model with xgb using default parameter grid."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result = train_model(X, y, "xgb", use_grid=True, random_state=42)
    
    assert "model" in result
    assert isinstance(result["model"], XGBRegressor)
    assert result["cv_results"] is not None
    assert result["best_params"] is not None
    print("✓ test_train_model_xgb_with_default_grid passed")


def test_train_model_lgbm_without_grid():
    """Test train_model with lgbm without GridSearchCV."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result = train_model(X, y, "lgbm", use_grid=False, random_state=42)
    
    assert "model" in result
    assert isinstance(result["model"], LGBMRegressor)
    assert result["cv_results"] is None
    assert result["best_params"] is None
    print("✓ test_train_model_lgbm_without_grid passed")


def test_train_model_deterministic():
    """Test train_model produces deterministic results with same random_state."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result1 = train_model(X, y, "xgb", use_grid=False, random_state=42)
    result2 = train_model(X, y, "xgb", use_grid=False, random_state=42)
    
    pred1 = result1["model"].predict(X)
    pred2 = result2["model"].predict(X)
    
    assert np.allclose(pred1, pred2)
    print("✓ test_train_model_deterministic passed")


def test_train_model_custom_cv():
    """Test train_model respects custom cv parameter."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    custom_grid = {"C": [1.0, 10.0], "kernel": ["linear"]}
    result = train_model(X, y, "svr", param_grid=custom_grid, cv=3, use_grid=True, random_state=42)
    
    assert "model" in result
    assert result["cv_results"] is not None
    print("✓ test_train_model_custom_cv passed")


def test_train_model_custom_scoring():
    """Test train_model respects custom scoring parameter."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result = train_model(X, y, "mlr", use_grid=True, scoring="neg_mean_squared_error", random_state=42)
    
    assert "model" in result
    assert result["model"] is not None
    print("✓ test_train_model_custom_scoring passed")


def test_train_model_fitted():
    """Test that returned model is fitted and can predict."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result = train_model(X, y, "mlr", use_grid=False, random_state=42)
    
    predictions = result["model"].predict(X)
    assert len(predictions) == len(y)
    assert isinstance(predictions, np.ndarray)
    print("✓ test_train_model_fitted passed")


def test_return_types():
    """Test that functions return correct types."""
    model = get_model("mlr")
    assert hasattr(model, 'fit')
    
    grid = get_default_param_grid("svr")
    assert isinstance(grid, dict)
    
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    result = train_model(X, y, "mlr", use_grid=False, random_state=42)
    assert isinstance(result, dict)
    assert "model" in result
    assert "cv_results" in result
    assert "best_params" in result
    print("✓ test_return_types passed")


def test_param_grid_conservative():
    """Test that default parameter grids are conservative (small)."""
    grid_svr = get_default_param_grid("svr")
    assert len(grid_svr["C"]) <= 3
    assert len(grid_svr["kernel"]) <= 2
    
    grid_xgb = get_default_param_grid("xgb")
    assert len(grid_xgb["n_estimators"]) <= 2
    assert len(grid_xgb["max_depth"]) <= 2
    assert len(grid_xgb["learning_rate"]) <= 2
    
    grid_lgbm = get_default_param_grid("lgbm")
    assert len(grid_lgbm["n_estimators"]) <= 2
    assert len(grid_lgbm["max_depth"]) <= 2
    print("✓ test_param_grid_conservative passed")


def test_all_models():
    """Test that all four models can be trained successfully."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 3), columns=['f1', 'f2', 'f3'])
    y = pd.Series(np.random.randn(50))
    
    for model_name in ["mlr", "svr", "xgb", "lgbm"]:
        result = train_model(X, y, model_name, use_grid=False, random_state=42)
        assert result["model"] is not None
        predictions = result["model"].predict(X)
        assert len(predictions) == len(y)
    
    print("✓ test_all_models passed")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing src/training.py")
    print("=" * 60)
    print()
    
    tests = [
        test_get_model_mlr,
        test_get_model_svr,
        test_get_model_xgb,
        test_get_model_lgbm,
        test_get_model_with_random_state,
        test_get_model_invalid,
        test_get_default_param_grid_mlr,
        test_get_default_param_grid_svr,
        test_get_default_param_grid_xgb,
        test_get_default_param_grid_lgbm,
        test_get_default_param_grid_invalid,
        test_train_model_mlr_with_grid,
        test_train_model_mlr_without_grid,
        test_train_model_svr_with_custom_grid,
        test_train_model_xgb_with_default_grid,
        test_train_model_lgbm_without_grid,
        test_train_model_deterministic,
        test_train_model_custom_cv,
        test_train_model_custom_scoring,
        test_train_model_fitted,
        test_return_types,
        test_param_grid_conservative,
        test_all_models,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} failed: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
