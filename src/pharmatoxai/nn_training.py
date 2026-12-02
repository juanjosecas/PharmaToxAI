"""
Neural network training utilities for QSAR/QSPR (PyTorch).

Features
- Robust DataLoader prep (optional stratified split for classification)
- Early stopping (val_loss)
- ReduceLROnPlateau scheduler (val_loss)
- Mixed precision (AMP) on CUDA
- Clean history tracking (pandas DataFrame)
- Predict + predict_proba helpers

Notes
- Regression: supports model outputs (N,) or (N,1); targets are (N,)
- Classification: expects logits (N,C); targets are int64 class indices (N,)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional, Tuple, Union, List

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# -------------------------
# Torch import gate
# -------------------------
def _check_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import TensorDataset, DataLoader
        return torch, nn, F, TensorDataset, DataLoader
    except ImportError:
        raise ImportError("PyTorch is required. Install with: pip install torch")


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int = 42) -> None:
    torch, *_ = _check_torch()
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------
# Numpy conversion helpers
# -------------------------
ArrayLike = Union[np.ndarray, pd.DataFrame, pd.Series]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x.to_numpy()
    raise ValueError("Input must be a numpy ndarray or pandas DataFrame/Series")


def _ensure_numpy_Xy(X: ArrayLike, y: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    X_arr = _to_numpy(X)

    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y DataFrame must have a single column")
        y_arr = y.iloc[:, 0].to_numpy()
    else:
        y_arr = _to_numpy(y)

    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr.ravel()
    if y_arr.ndim != 1:
        raise ValueError("y must be 1D (shape (n_samples,))")

    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"X and y length mismatch: {X_arr.shape[0]} vs {y_arr.shape[0]}")

    return X_arr, y_arr


def _as_numeric_feature_array(X: ArrayLike) -> np.ndarray:
    """Return a 2D float feature matrix, coercing invalid values to NaN."""
    X_arr = _to_numpy(X)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2D (shape (n_samples, n_features))")

    try:
        X_num = X_arr.astype(float, copy=True)
    except (TypeError, ValueError):
        X_num = pd.DataFrame(X_arr).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    X_num[~np.isfinite(X_num)] = np.nan
    return X_num


def _nan_fill_values(X_arr: np.ndarray, manage_nan: str) -> np.ndarray:
    if manage_nan == "median":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values = np.nanmedian(X_arr, axis=0)
    elif manage_nan == "mean":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values = np.nanmean(X_arr, axis=0)
    elif manage_nan == "zero":
        values = np.zeros(X_arr.shape[1], dtype=float)
    else:
        raise ValueError("manage_nan must be 'median', 'mean', 'zero', 'drop', or None")

    values = np.asarray(values, dtype=float)
    values[np.isnan(values)] = 0.0
    return values


def handle_nn_feature_nans(
    X: ArrayLike,
    manage_nan: Optional[str] = "median",
    fill_values: Optional[Union[np.ndarray, List[float]]] = None,
    allow_drop: bool = True,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Simple NaN/inf handling for neural-network feature matrices.

    Strategies:
        - 'median'/'mean': impute with training/batch values.
        - 'zero': replace missing values with 0.
        - 'drop': drop rows containing missing values.
        - None: leave values untouched, but raise if NaN/inf are present.

    If fill_values is provided, those values are used for imputation. This is
    the inference-safe path because values learned from training can be reused.
    """
    X_arr = _as_numeric_feature_array(X)
    nan_mask = np.isnan(X_arr)
    n_missing = int(nan_mask.sum())

    info: Dict[str, Any] = {
        "manage_nan": manage_nan,
        "n_missing_values": n_missing,
        "n_rows_before": int(X_arr.shape[0]),
        "n_features": int(X_arr.shape[1]),
        "n_rows_dropped": 0,
        "fill_values": None,
    }

    if n_missing == 0:
        return (X_arr, info) if return_info else X_arr

    if manage_nan is None:
        raise ValueError("Feature matrix contains NaN/inf values and manage_nan=None")

    if manage_nan == "drop":
        if not allow_drop:
            raise ValueError("Feature matrix contains NaN/inf values and manage_nan='drop' is not allowed here")
        row_mask = ~nan_mask.any(axis=1)
        X_arr = X_arr[row_mask]
        info["n_rows_dropped"] = int((~row_mask).sum())
        info["row_mask"] = row_mask
        if X_arr.shape[0] == 0:
            raise ValueError("All rows were dropped while handling NaN/inf values.")
        return (X_arr, info) if return_info else X_arr

    if manage_nan not in {"median", "mean", "zero"}:
        raise ValueError("manage_nan must be 'median', 'mean', 'zero', 'drop', or None")

    if fill_values is None:
        values = _nan_fill_values(X_arr, manage_nan)
    else:
        values = np.asarray(fill_values, dtype=float)
        if values.shape[0] != X_arr.shape[1]:
            raise ValueError(
                f"fill_values length mismatch: expected {X_arr.shape[1]}, got {values.shape[0]}"
            )
        values[np.isnan(values)] = 0.0

    rows, cols = np.where(nan_mask)
    X_arr[rows, cols] = values[cols]
    info["fill_values"] = values
    return (X_arr, info) if return_info else X_arr


def _is_classification_target(y: np.ndarray) -> bool:
    # int targets -> classification, float -> regression
    return np.issubdtype(y.dtype, np.integer)


# -------------------------
# DataLoader prep
# -------------------------
def prepare_data_loaders(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_val: Optional[ArrayLike] = None,
    y_val: Optional[ArrayLike] = None,
    batch_size: int = 64,
    val_split: float = 0.2,
    random_state: int = 42,
    stratify: Optional[bool] = None,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    manage_nan: Optional[str] = None,
) -> Tuple[Any, Optional[Any]]:
    """
    If X_val/y_val is None, splits from training set.
    For classification, you can stratify the split to preserve class proportions.

    pin_memory defaults to True when CUDA is available.
    """
    torch, _, _, TensorDataset, DataLoader = _check_torch()

    X_arr, y_arr = _ensure_numpy_Xy(X_train, y_train)
    X_arr, nan_info = handle_nn_feature_nans(
        X_arr, manage_nan=manage_nan, allow_drop=True, return_info=True
    )
    if manage_nan == "drop" and "row_mask" in nan_info:
        y_arr = y_arr[nan_info["row_mask"]]

    if X_val is not None and y_val is not None:
        Xv, yv = _ensure_numpy_Xy(X_val, y_val)
        Xv, val_nan_info = handle_nn_feature_nans(
            Xv, manage_nan=manage_nan, allow_drop=True, return_info=True
        )
        if manage_nan == "drop" and "row_mask" in val_nan_info:
            yv = yv[val_nan_info["row_mask"]]
    else:
        Xv, yv = None, None

    set_seed(random_state)

    if pin_memory is None:
        pin_memory = bool(torch.cuda.is_available())

    # Decide stratify default if not provided
    if stratify is None:
        stratify = _is_classification_target(y_arr)

    # Split if needed
    if Xv is None and val_split and val_split > 0:
        from sklearn.model_selection import train_test_split

        strat = y_arr if stratify else None
        X_arr, Xv, y_arr, yv = train_test_split(
            X_arr,
            y_arr,
            test_size=float(val_split),
            random_state=int(random_state),
            shuffle=True,
            stratify=strat,
        )

    # Cast X always float32
    X_t = torch.from_numpy(X_arr.astype(np.float32, copy=False))

    # Cast y based on task
    if _is_classification_target(y_arr):
        y_t = torch.from_numpy(y_arr.astype(np.int64, copy=False))
    else:
        y_t = torch.from_numpy(y_arr.astype(np.float32, copy=False))

    train_ds = TensorDataset(X_t, y_t)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
    )

    val_loader = None
    if Xv is not None and yv is not None:
        Xv_t = torch.from_numpy(Xv.astype(np.float32, copy=False))
        if _is_classification_target(yv):
            yv_t = torch.from_numpy(yv.astype(np.int64, copy=False))
        else:
            yv_t = torch.from_numpy(yv.astype(np.float32, copy=False))

        val_ds = TensorDataset(Xv_t, yv_t)
        val_loader = DataLoader(
            val_ds,
            batch_size=int(batch_size),
            shuffle=False,
            drop_last=False,
            num_workers=int(num_workers),
            pin_memory=bool(pin_memory),
        )

    return train_loader, val_loader


# -------------------------
# LR scheduler helper
# -------------------------
def _reduce_on_plateau(optimizer, factor=0.5, patience=5, min_lr=1e-6):
    torch, *_ = _check_torch()
    import inspect

    cls = torch.optim.lr_scheduler.ReduceLROnPlateau
    kwargs = dict(
        optimizer=optimizer,
        mode="min",
        factor=float(factor),
        patience=int(patience),
        min_lr=float(min_lr),
    )
    if "verbose" in inspect.signature(cls.__init__).parameters:
        kwargs["verbose"] = False
    return cls(**kwargs)

def nn_scaler(X_train, X_test, manage_nan="median"):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler
# -------------------------
# AMP helpers (new + legacy)
# -------------------------
def _amp_tools():
    torch, *_ = _check_torch()
    # Prefer torch.amp (newer), fallback to torch.cuda.amp (older)
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.autocast, torch.amp.GradScaler
    return torch.cuda.amp.autocast, torch.cuda.amp.GradScaler


def _prepare_nn_internal_validation(X_arr, y_arr, *, manage_nan, val_split, random_state, stratify, groups=None):
    """Fit imputation and scaling on the internal training subset only."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    # Dropping invalid rows does not estimate statistics from validation data.
    if manage_nan == "drop":
        X_arr, nan_info = handle_nn_feature_nans(
            X_arr, manage_nan="drop", return_info=True
        )
        if "row_mask" in nan_info:
            y_arr = y_arr[nan_info["row_mask"]]
            if groups is not None:
                groups = groups[nan_info["row_mask"]]
    else:
        X_arr = _as_numeric_feature_array(X_arr)
        nan_info = {
            "n_missing_values": int(np.isnan(X_arr).sum()),
            "n_rows_dropped": 0,
            "fill_values": None,
        }

    if groups is not None and val_split and val_split > 0:
        from sklearn.model_selection import GroupShuffleSplit
        indices_train, indices_val = next(GroupShuffleSplit(
            n_splits=1, test_size=float(val_split), random_state=random_state
        ).split(X_arr, y_arr, groups))
    elif val_split and val_split > 0:
        indices_train, indices_val = train_test_split(
            np.arange(len(y_arr)), test_size=float(val_split),
            random_state=int(random_state), shuffle=True,
            stratify=y_arr if stratify else None,
        )
    else:
        indices_train = np.arange(len(y_arr))
        indices_val = None

    X_train, train_info = handle_nn_feature_nans(
        X_arr[indices_train], manage_nan=manage_nan, return_info=True
    )
    fill_values = train_info.get("fill_values")
    if fill_values is None and manage_nan in {"median", "mean", "zero"}:
        fill_values = _nan_fill_values(X_arr[indices_train], manage_nan)
    nan_info["fill_values"] = fill_values
    nan_info["indices_train"] = indices_train
    nan_info["indices_val"] = indices_val

    if indices_val is not None:
        X_val = handle_nn_feature_nans(
            X_arr[indices_val], manage_nan=manage_nan,
            fill_values=fill_values,
        )
    else:
        X_val = None

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val) if X_val is not None else None
    X_all = handle_nn_feature_nans(
        X_arr, manage_nan=manage_nan, fill_values=fill_values
    )
    X_all_scaled = scaler.transform(X_all)
    return (
        X_train_scaled, y_arr[indices_train], X_val_scaled,
        y_arr[indices_val] if indices_val is not None else None,
        X_all_scaled, y_arr, scaler, nan_info,
    )


# =====================================================================
# High-level training functions (analogous to training.py)
# =====================================================================
# These are the main entry points for neural network training.
# Replicate structure and logic from training.train_qsar_regression()
# and training.train_qsar_classification() for consistency.


def train_gnn_regression(X, y, **kwargs):
    """Train native graph regression through the neural network API."""
    from pharmatoxai.pyg_training import PyGRegressor
    model = PyGRegressor(**kwargs).fit(X, y)
    return {"model": model, "model_type": "pyg_gine", "task": "regression",
            "history": pd.DataFrame(model.history_)}


def train_nn_regression(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    model: Optional[Any] = None,
    hidden_layers: Tuple[int, ...] = (256, 128),
    dropout: float = 0.3,
    use_batch_norm: bool = True,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    val_split: float = 0.2,
    early_stopping_patience: int = 20,
    min_delta: float = 1e-4,
    device: Optional[str] = None,
    use_amp: bool = True,
    clip_grad_norm: Optional[float] = None,
    manage_nan: str = "median",
    random_state: int = 42,
    verbose: bool = True,
    loss: str = "mse",
    aca_config: Optional[Dict[str, Any]] = None,
    smiles: Optional[ArrayLike] = None,
    validation_groups: Optional[ArrayLike] = None,
    validation_strategy: str = "random",
    batch_strategy: str = "random",
) -> Dict[str, Any]:
    """
    High-level neural network regression trainer.
    
    Replicates structure and logic of training.train_qsar_regression()
    for PyTorch neural networks. Handles data prep, model creation,
    training with early stopping, and comprehensive artifact tracking.
    
    Args:
        X: Feature matrix (numpy array or DataFrame)
        y: Target values (numpy array or Series)
        model: Pre-built PyTorch model or None to auto-create MLP
        hidden_layers: Tuple of hidden layer sizes for auto-created MLP
        dropout: Dropout probability for regularization
        use_batch_norm: Whether to use batch normalization
        epochs: Maximum number of training epochs
        learning_rate: Learning rate for AdamW optimizer
        weight_decay: L2 regularization strength
        batch_size: Batch size for DataLoader
        val_split: Validation split ratio (0-1)
        early_stopping_patience: Patience for early stopping (epochs)
        min_delta: Minimum validation loss change to reset patience
        device: Device to train on ('cuda', 'cpu', or None for auto)
        use_amp: Whether to use automatic mixed precision (AMP)
        clip_grad_norm: Gradient clipping norm (None to disable)
        manage_nan: How to handle NaNs ('median', 'mean', 'drop', or None)
        random_state: Random seed for reproducibility
        verbose: Whether to print training progress
        
    Returns:
        Dictionary with model, history, metrics, and metadata (artifact).
    """
    import time
    from datetime import datetime
    from sklearn.preprocessing import StandardScaler
    import sklearn.metrics
    
    if loss not in ("mse", "aca"):
        raise ValueError("loss must be mse or aca")
    if aca_config is not None and loss != "aca":
        raise ValueError("aca_config requires loss='aca'")
    if validation_strategy not in ("random", "scaffold", "group"):
        raise ValueError("Invalid validation_strategy")
    if batch_strategy not in ("random", "analogue"):
        raise ValueError("Invalid batch_strategy")
    if batch_strategy == "analogue" and (smiles is None or loss != "aca"):
        raise ValueError("Analogue batches require structural ACA")
    if validation_strategy == "scaffold":
        if smiles is None or validation_groups is not None:
            raise ValueError("Scaffold validation requires smiles and no explicit groups")
    elif (validation_strategy == "group") != (validation_groups is not None):
        raise ValueError("Explicit groups require validation_strategy='group'")
    if smiles is not None and loss != "aca" and validation_strategy != "scaffold":
        raise ValueError("smiles requires ACA or scaffold validation")
    config = dict(aca_config or {})
    fp_options = {k: config.pop(k) for k in ("radius", "n_bits", "use_chirality") if k in config}
    if smiles is None and (fp_options or "similarity_threshold" in config):
        raise ValueError("Structural ACA options require smiles")
    set_seed(random_state)
    start_timer = time.time()
    
    # Convert to numpy arrays
    X_arr, y_arr = _ensure_numpy_Xy(X, y)
    original_features = list(X.columns) if isinstance(X, pd.DataFrame) else [f"feature_{i}" for i in range(X_arr.shape[1])]
    y_arr = pd.to_numeric(pd.Series(y_arr), errors="coerce").to_numpy(dtype=float)
    
    # Handle NaNs in y
    mask = ~pd.isna(y_arr)
    if not np.any(mask):
        raise ValueError("All target values are NaN.")
    if smiles is not None:
        if hasattr(X, "index") and hasattr(smiles, "index") and not callable(smiles.index):
            if not X.index.equals(smiles.index):
                raise ValueError("SMILES and X indices differ")
        smiles = np.asarray(smiles, dtype=object)
        if smiles.ndim != 1 or len(smiles) != len(mask):
            raise ValueError("SMILES must align with X and y")
        smiles = smiles[mask]
    if validation_strategy == "scaffold":
        from pharmatoxai.cliff_sampling import scaffold_groups
        validation_groups = scaffold_groups(smiles)
    elif validation_groups is not None:
        if isinstance(X, pd.DataFrame) and isinstance(validation_groups, pd.Series):
            if not X.index.equals(validation_groups.index):
                raise ValueError("Group and X indices differ")
        validation_groups = np.asarray(validation_groups)
        if validation_groups.ndim != 1 or len(validation_groups) != len(mask):
            raise ValueError("Groups must align with X and y")
        validation_groups = validation_groups[mask]
        if pd.isna(validation_groups).any():
            raise ValueError("Missing validation groups")
    X_arr = X_arr[mask]
    y_arr = y_arr[mask]
    
    (X_train_scaled, y_train_internal, X_val_scaled, y_val_internal,
     X_scaled, y_arr, scaler, nan_info) = _prepare_nn_internal_validation(
        X_arr, y_arr, manage_nan=manage_nan, val_split=val_split,
        random_state=random_state, stratify=False, groups=validation_groups,
    )
    n_samples, n_features = X_scaled.shape

    if model is None:
        from pharmatoxai.nn_models import create_mlp_regressor
        model = create_mlp_regressor(
            input_dim=n_features, hidden_layers=hidden_layers,
            dropout=dropout, use_batch_norm=use_batch_norm,
        )

    train_loader, val_loader = prepare_data_loaders(
        X_train_scaled, y_train_internal,
        X_val=X_val_scaled, y_val=y_val_internal,
        batch_size=batch_size, val_split=0,
        random_state=random_state, stratify=False,
    )

    if smiles is not None and loss == "aca":
        from pharmatoxai.contrastive_learning import morgan_fingerprints
        if manage_nan == "drop" and "row_mask" in nan_info:
            smiles = smiles[nan_info["row_mask"]]
        fps = morgan_fingerprints(smiles[nan_info["indices_train"]], **fp_options)
        torch, _, _, TensorDataset, DataLoader = _check_torch()
        x_t, y_t = train_loader.dataset.tensors
        dataset = TensorDataset(x_t, y_t, torch.from_numpy(fps))
        if batch_strategy == "analogue":
            from pharmatoxai.cliff_sampling import AnalogueBatchSampler
            if use_batch_norm and len(dataset) % batch_size == 1:
                raise ValueError("Choose a batch size avoiding a singleton batch with batch normalization")
            train_loader = DataLoader(
                dataset, batch_sampler=AnalogueBatchSampler(fps, batch_size, random_state),
                pin_memory=train_loader.pin_memory,
            )
        else:
            train_loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=True,
                pin_memory=train_loader.pin_memory,
            )

    # Train model
    trained_model, history = _train_nn_regressor_loop(
        model=model, train_loader=train_loader, val_loader=val_loader,
        epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay,
        early_stopping_patience=early_stopping_patience, min_delta=min_delta,
        device=device, use_amp=use_amp, clip_grad_norm=clip_grad_norm, verbose=verbose,
        loss_name=loss, aca_config=config,
    )
    
    training_time = time.time() - start_timer
    
    # Calculate metrics
    y_pred = predict_nn(trained_model, X_scaled, device=device, use_amp=use_amp)
    
    performance = {
        "r2": float(sklearn.metrics.r2_score(y_arr, y_pred)),
        "rmse": float(np.sqrt(sklearn.metrics.mean_squared_error(y_arr, y_pred))),
        "mae": float(sklearn.metrics.mean_absolute_error(y_arr, y_pred)),
        "mape": float(sklearn.metrics.mean_absolute_percentage_error(y_arr, y_pred)),
    }
    
    device_used = device or ("cuda" if _check_torch()[0].cuda.is_available() else "cpu")
    
    # Build artifact
    artifact = {
        "model": trained_model,
        "model_type": "mlp_regressor",
        "task": "regression",
        "features": {
            "original_features": original_features,
            "selected_features": original_features,
            "final_features_used": original_features,
            "n_original": len(original_features),
            "n_selected": len(original_features),
            "n_final": len(original_features),
        },
        "preprocessing": {
            "scaler": type(scaler).__name__,
            "scaler_object": scaler,
            "manage_nan": manage_nan,
            "nan_fill_values": nan_info.get("fill_values"),
            "nan_missing_values": nan_info.get("n_missing_values", 0),
            "nan_rows_dropped": nan_info.get("n_rows_dropped", 0),
        },
        "training": {
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "n_epochs_run": len(history),
            "loss": loss,
            "aca_structural": smiles is not None and loss == "aca",
            "validation_strategy": validation_strategy,
            "batch_strategy": batch_strategy,
            "n_internal_train": len(nan_info["indices_train"]),
            "n_internal_val": len(nan_info["indices_val"]) if nan_info["indices_val"] is not None else 0,
            "aca_config": dict(aca_config or {}) if loss == "aca" else None,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "early_stopping_patience": early_stopping_patience,
            "val_split": val_split,
            "random_state": random_state,
            "training_time": training_time,
            "training_datetime": datetime.now(),
            "device": device_used,
            "use_amp": use_amp,
        },
        "model_config": {
            "hidden_layers": hidden_layers,
            "dropout": dropout,
            "use_batch_norm": use_batch_norm,
        },
        "performance": performance,
        "history": history,
    }
    
    return artifact


def train_nn_classification(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    model: Optional[Any] = None,
    hidden_layers: Tuple[int, ...] = (256, 128),
    dropout: float = 0.3,
    use_batch_norm: bool = True,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    val_split: float = 0.2,
    early_stopping_patience: int = 20,
    min_delta: float = 1e-4,
    class_weights: Optional[np.ndarray] = None,
    label_smoothing: float = 0.0,
    device: Optional[str] = None,
    use_amp: bool = True,
    clip_grad_norm: Optional[float] = None,
    manage_nan: str = "median",
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    High-level neural network classification trainer.
    
    Replicates structure and logic of training.train_qsar_classification()
    for PyTorch neural networks.
    
    Args:
        X: Feature matrix (numpy array or DataFrame)
        y: Class labels (numpy array or Series)
        model: Pre-built PyTorch model or None to auto-create MLP
        hidden_layers: Tuple of hidden layer sizes for auto-created MLP
        dropout: Dropout probability for regularization
        use_batch_norm: Whether to use batch normalization
        epochs: Maximum number of training epochs
        learning_rate: Learning rate for AdamW optimizer
        weight_decay: L2 regularization strength
        batch_size: Batch size for DataLoader
        val_split: Validation split ratio (0-1)
        early_stopping_patience: Patience for early stopping (epochs)
        min_delta: Minimum validation loss change to reset patience
        class_weights: Optional class weights for imbalanced data
        label_smoothing: Label smoothing factor (0-1)
        device: Device to train on ('cuda', 'cpu', or None for auto)
        use_amp: Whether to use automatic mixed precision (AMP)
        clip_grad_norm: Gradient clipping norm (None to disable)
        manage_nan: How to handle NaNs ('median', 'mean', 'drop', or None)
        random_state: Random seed for reproducibility
        verbose: Whether to print training progress
        
    Returns:
        Dictionary with model, history, metrics, and metadata (artifact).
    """
    import time
    from datetime import datetime
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    import sklearn.metrics
    
    set_seed(random_state)
    start_timer = time.time()
    
    # Convert and validate
    X_arr, y_arr = _ensure_numpy_Xy(X, y)
    original_features = list(X.columns) if isinstance(X, pd.DataFrame) else [f"feature_{i}" for i in range(X_arr.shape[1])]
    
    # Handle NaNs in y
    mask = ~pd.isna(y_arr)
    if not np.any(mask):
        raise ValueError("All target values are NaN.")
    X_arr = X_arr[mask]
    y_arr = y_arr[mask]
    
    # Encode labels if necessary
    if not np.issubdtype(y_arr.dtype, np.integer):
        le = LabelEncoder()
        y_arr = le.fit_transform(y_arr)
        class_mapping = dict(enumerate(le.classes_))
    else:
        class_mapping = {i: i for i in np.unique(y_arr)}
        le = None
    
    (X_train_scaled, y_train_internal, X_val_scaled, y_val_internal,
     X_scaled, y_arr, scaler, nan_info) = _prepare_nn_internal_validation(
        X_arr, y_arr, manage_nan=manage_nan, val_split=val_split,
        random_state=random_state, stratify=True,
    )
    n_samples, n_features = X_scaled.shape
    n_classes = len(np.unique(y_arr))

    if model is None:
        from pharmatoxai.nn_models import create_mlp_classifier
        model = create_mlp_classifier(
            input_dim=n_features, num_classes=n_classes,
            hidden_layers=hidden_layers, dropout=dropout,
            use_batch_norm=use_batch_norm,
        )

    train_loader, val_loader = prepare_data_loaders(
        X_train_scaled, y_train_internal,
        X_val=X_val_scaled, y_val=y_val_internal,
        batch_size=batch_size, val_split=0,
        random_state=random_state, stratify=True,
    )

    # Train model
    trained_model, history = _train_nn_classifier_loop(
        model=model, train_loader=train_loader, val_loader=val_loader,
        epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay,
        early_stopping_patience=early_stopping_patience, min_delta=min_delta,
        class_weights=class_weights, label_smoothing=label_smoothing,
        device=device, use_amp=use_amp, clip_grad_norm=clip_grad_norm, verbose=verbose,
    )
    
    training_time = time.time() - start_timer
    
    # Calculate metrics
    y_pred = predict_nn(trained_model, X_scaled, device=device, use_amp=use_amp)
    
    try:
        y_proba = predict_proba_nn(trained_model, X_scaled, device=device, use_amp=use_amp)
    except Exception:
        y_proba = None
    
    performance = {
        "accuracy": float(sklearn.metrics.accuracy_score(y_arr, y_pred)),
        "f1_macro": float(sklearn.metrics.f1_score(y_arr, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(sklearn.metrics.f1_score(y_arr, y_pred, average="weighted", zero_division=0)),
    }
    
    # ROC-AUC
    try:
        if n_classes == 2:
            performance["roc_auc"] = float(sklearn.metrics.roc_auc_score(y_arr, y_proba[:, 1] if y_proba is not None else y_pred))
        else:
            performance["roc_auc"] = float(sklearn.metrics.roc_auc_score(
                y_arr, y_proba if y_proba is not None else y_pred,
                multi_class="ovr", average="weighted"
            ))
    except Exception:
        pass
    
    device_used = device or ("cuda" if _check_torch()[0].cuda.is_available() else "cpu")
    
    # Build artifact
    artifact = {
        "model": trained_model,
        "model_type": "mlp_classifier",
        "task": "classification",
        "n_classes": n_classes,
        "class_mapping": class_mapping,
        "label_encoder": le,
        "features": {
            "original_features": original_features,
            "selected_features": original_features,
            "final_features_used": original_features,
            "n_original": len(original_features),
            "n_selected": len(original_features),
            "n_final": len(original_features),
        },
        "preprocessing": {
            "scaler": type(scaler).__name__,
            "scaler_object": scaler,
            "manage_nan": manage_nan,
            "nan_fill_values": nan_info.get("fill_values"),
            "nan_missing_values": nan_info.get("n_missing_values", 0),
            "nan_rows_dropped": nan_info.get("n_rows_dropped", 0),
        },
        "training": {
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "n_classes": n_classes,
            "n_epochs_run": len(history),
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "early_stopping_patience": early_stopping_patience,
            "val_split": val_split,
            "random_state": random_state,
            "training_time": training_time,
            "training_datetime": datetime.now(),
            "device": device_used,
            "use_amp": use_amp,
        },
        "model_config": {
            "hidden_layers": hidden_layers,
            "dropout": dropout,
            "use_batch_norm": use_batch_norm,
            "label_smoothing": label_smoothing,
        },
        "performance": performance,
        "history": history,
    }
    
    return artifact


# =====================================================================
# Internal training loops (low-level, used by high-level functions)
# =====================================================================
def _train_nn_regressor_loop(
    model: Any,
    train_loader: Any,
    val_loader: Optional[Any] = None,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 20,
    min_delta: float = 1e-4,
    device: Optional[str] = None,
    use_amp: bool = True,
    clip_grad_norm: Optional[float] = None,
    verbose: bool = True,
    loss_name: str = "mse",
    aca_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, pd.DataFrame]:
    """
    Internal training loop for neural network regression.
    
    This is a low-level function used internally by train_nn_regression().
    Should not typically be called directly by users.
    """
    torch, nn, _, _, _ = _check_torch()

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)

    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    criterion = nn.MSELoss()
    scheduler = _reduce_on_plateau(optimizer)

    autocast, GradScaler = _amp_tools()
    amp_enabled = bool(use_amp and dev.type == "cuda")
    scaler = GradScaler(enabled=amp_enabled)

    history: List[Dict[str, float]] = []
    best_val = float("inf")
    best_state = None
    patience = 0

    for epoch in range(1, int(epochs) + 1):
        # ---- train
        model.train()
        running = 0.0
        n_train = 0
        triplet_count = 0
        ranking_sum = 0.0
        regression_sum = 0.0
        empty_batches = 0

        for batch in train_loader:
            Xb, yb = batch[:2]
            fingerprints = batch[2] if len(batch) == 3 else None
            Xb = Xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=dev.type, enabled=amp_enabled):
                if loss_name == "aca":
                    from pharmatoxai.contrastive_learning import activity_contrastive_loss
                    pred, embedding = model(Xb, return_embeddings=True)
                else:
                    pred = model(Xb)
                    if pred.ndim == 2 and pred.shape[1] == 1:
                        pred = pred.squeeze(1)
                    loss = criterion(pred, yb)
            if loss_name == "aca":
                loss, reg, ranking, count = activity_contrastive_loss(
                    pred, yb, embedding, fingerprints=fingerprints, **(aca_config or {})
                )
                triplet_count += count
                empty_batches += int(count == 0)
                ranking_sum += float(ranking.detach()) * count
                regression_sum += float(reg.detach()) * len(yb)

            scaler.scale(loss).backward()

            if clip_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_grad_norm))

            scaler.step(optimizer)
            scaler.update()

            bs = int(Xb.size(0))
            running += float(loss.item()) * bs
            n_train += bs

        train_loss = running / max(n_train, 1)

        # ---- val
        row: Dict[str, float] = {"epoch": float(epoch), "train_loss": float(train_loss)}

        if loss_name == "aca":
            row.update(train_triplets=triplet_count, empty_triplet_batches=empty_batches,
                       train_ranking_loss=ranking_sum / max(triplet_count, 1),
                       train_regression_loss=regression_sum / max(n_train, 1))
        if val_loader is not None:
            model.eval()
            v_running = 0.0
            n_val = 0
            y_true_all: List[np.ndarray] = []
            y_pred_all: List[np.ndarray] = []

            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb = Xb.to(dev, non_blocking=True)
                    yb = yb.to(dev, non_blocking=True).float()

                    with autocast(device_type=dev.type, enabled=amp_enabled):
                        pred = model(Xb)
                        if pred.ndim == 2 and pred.shape[1] == 1:
                            pred = pred.squeeze(1)
                        loss = criterion(pred, yb)

                    bs = int(Xb.size(0))
                    v_running += float(loss.item()) * bs
                    n_val += bs

                    y_true_all.append(yb.detach().cpu().numpy())
                    y_pred_all.append(pred.detach().cpu().numpy())

            val_loss = v_running / max(n_val, 1)

            y_true = np.concatenate(y_true_all, axis=0)
            y_pred = np.concatenate(y_pred_all, axis=0)

            row.update(
                {
                    "val_loss": float(val_loss),
                    "val_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                    "val_mae": float(mean_absolute_error(y_true, y_pred)),
                    "val_r2": float(r2_score(y_true, y_pred)),
                }
            )

            scheduler.step(val_loss)

            # Early stopping
            if val_loss < (best_val - float(min_delta)):
                best_val = float(val_loss)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= int(early_stopping_patience):
                    if verbose:
                        print(f"Early stopping at epoch {epoch}")
                    break

        history.append(row)

        if verbose and (epoch == 1 or epoch % 10 == 0):
            if val_loader is None:
                print(f"Epoch {epoch:3d}: train_loss={train_loss:.6f}")
            else:
                print(f"Epoch {epoch:3d}: train_loss={train_loss:.6f}  val_loss={row['val_loss']:.6f}  val_r2={row['val_r2']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, pd.DataFrame(history)


def _train_nn_classifier_loop(
    model: Any,
    train_loader: Any,
    val_loader: Optional[Any] = None,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 20,
    min_delta: float = 1e-4,
    class_weights: Optional[np.ndarray] = None,
    label_smoothing: float = 0.0,
    device: Optional[str] = None,
    use_amp: bool = True,
    clip_grad_norm: Optional[float] = None,
    verbose: bool = True,
) -> Tuple[Any, pd.DataFrame]:
    """
    Internal training loop for neural network classification.
    
    This is a low-level function used internally by train_nn_classification().
    Should not typically be called directly by users.
    """
    torch, nn, F, _, _ = _check_torch()

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)

    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    w_t = None
    if class_weights is not None:
        w_t = torch.from_numpy(np.asarray(class_weights, dtype=np.float32)).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    criterion = nn.CrossEntropyLoss(weight=w_t, label_smoothing=float(label_smoothing))
    scheduler = _reduce_on_plateau(optimizer)

    autocast, GradScaler = _amp_tools()
    amp_enabled = bool(use_amp and dev.type == "cuda")
    scaler = GradScaler(enabled=amp_enabled)

    history: List[Dict[str, float]] = []
    best_val = float("inf")
    best_state = None
    patience = 0

    for epoch in range(1, int(epochs) + 1):
        # ---- train
        model.train()
        running = 0.0
        n_train = 0

        for Xb, yb in train_loader:
            Xb = Xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=dev.type, enabled=amp_enabled):
                logits = model(Xb)
                loss = criterion(logits, yb)

            scaler.scale(loss).backward()

            if clip_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_grad_norm))

            scaler.step(optimizer)
            scaler.update()

            bs = int(Xb.size(0))
            running += float(loss.item()) * bs
            n_train += bs

        train_loss = running / max(n_train, 1)

        # ---- val
        row: Dict[str, float] = {"epoch": float(epoch), "train_loss": float(train_loss)}

        if val_loader is not None:
            model.eval()
            v_running = 0.0
            n_val = 0
            y_true_all: List[np.ndarray] = []
            y_pred_all: List[np.ndarray] = []
            y_proba_all: List[np.ndarray] = []

            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb = Xb.to(dev, non_blocking=True)
                    yb = yb.to(dev, non_blocking=True)

                    with autocast(device_type=dev.type, enabled=amp_enabled):
                        logits = model(Xb)
                        loss = criterion(logits, yb)

                    bs = int(Xb.size(0))
                    v_running += float(loss.item()) * bs
                    n_val += bs

                    probs = F.softmax(logits, dim=1)
                    preds = torch.argmax(logits, dim=1)

                    y_true_all.append(yb.detach().cpu().numpy())
                    y_pred_all.append(preds.detach().cpu().numpy())
                    y_proba_all.append(probs.detach().cpu().numpy())

            val_loss = v_running / max(n_val, 1)

            y_true = np.concatenate(y_true_all, axis=0)
            y_pred = np.concatenate(y_pred_all, axis=0)
            y_proba = np.vstack(y_proba_all)

            row.update(
                {
                    "val_loss": float(val_loss),
                    "val_accuracy": float(accuracy_score(y_true, y_pred)),
                    "val_f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                }
            )

            # AUC (best effort)
            try:
                if y_proba.shape[1] == 2:
                    row["val_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
                else:
                    row["val_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
            except Exception:
                pass

            scheduler.step(val_loss)

            # Early stopping
            if val_loss < (best_val - float(min_delta)):
                best_val = float(val_loss)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= int(early_stopping_patience):
                    if verbose:
                        print(f"Early stopping at epoch {epoch}")
                    break

        history.append(row)

        if verbose and (epoch == 1 or epoch % 10 == 0):
            if val_loader is None:
                print(f"Epoch {epoch:3d}: train_loss={train_loss:.6f}")
            else:
                msg = f"Epoch {epoch:3d}: train_loss={train_loss:.6f}  val_loss={row['val_loss']:.6f}  val_acc={row['val_accuracy']:.4f}"
                if "val_auc" in row:
                    msg += f"  val_auc={row['val_auc']:.4f}"
                print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, pd.DataFrame(history)


# Backward-compatible low-level loop names used by older notebooks/docs.
train_nn_regressor = _train_nn_regressor_loop
train_nn_classifier = _train_nn_classifier_loop


# -------------------------
# Prediction helpers
# -------------------------
def predict_nn(
    model: Any,
    X: ArrayLike,
    batch_size: int = 256,
    device: Optional[str] = None,
    use_amp: bool = True,
    manage_nan: Optional[str] = None,
    nan_fill_values: Optional[Union[np.ndarray, List[float]]] = None,
) -> np.ndarray:
    torch, _, _, TensorDataset, DataLoader = _check_torch()

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()

    X_arr = handle_nn_feature_nans(
        X,
        manage_nan=manage_nan,
        fill_values=nan_fill_values,
        allow_drop=False,
    ).astype(np.float32, copy=False)
    X_t = torch.from_numpy(X_arr)

    dummy = torch.zeros(len(X_arr), dtype=torch.float32)
    ds = TensorDataset(X_t, dummy)
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False, drop_last=False)

    autocast, _ = _amp_tools()
    amp_enabled = bool(use_amp and dev.type == "cuda")

    outs: List[np.ndarray] = []
    with torch.no_grad():
        for Xb, _ in loader:
            Xb = Xb.to(dev, non_blocking=True)
            with autocast(device_type=dev.type, enabled=amp_enabled):
                out = model(Xb)
            out_np = out.detach().cpu().numpy()
            outs.append(out_np)

    pred = np.concatenate(outs, axis=0)
    if pred.ndim == 2 and pred.shape[1] == 1:
        pred = pred.ravel()
    return pred


def predict_proba_nn(
    model: Any,
    X: ArrayLike,
    batch_size: int = 256,
    device: Optional[str] = None,
    use_amp: bool = True,
    manage_nan: Optional[str] = None,
    nan_fill_values: Optional[Union[np.ndarray, List[float]]] = None,
) -> np.ndarray:
    torch, _, F, TensorDataset, DataLoader = _check_torch()

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()

    X_arr = handle_nn_feature_nans(
        X,
        manage_nan=manage_nan,
        fill_values=nan_fill_values,
        allow_drop=False,
    ).astype(np.float32, copy=False)
    X_t = torch.from_numpy(X_arr)

    dummy = torch.zeros(len(X_arr), dtype=torch.float32)
    ds = TensorDataset(X_t, dummy)
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False, drop_last=False)

    autocast, _ = _amp_tools()
    amp_enabled = bool(use_amp and dev.type == "cuda")

    probs_all: List[np.ndarray] = []
    with torch.no_grad():
        for Xb, _ in loader:
            Xb = Xb.to(dev, non_blocking=True)
            with autocast(device_type=dev.type, enabled=amp_enabled):
                logits = model(Xb)
                probs = F.softmax(logits, dim=1)
            probs_all.append(probs.detach().cpu().numpy())

    return np.vstack(probs_all)
