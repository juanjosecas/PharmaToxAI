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
) -> Tuple[Any, Optional[Any]]:
    """
    If X_val/y_val is None, splits from training set.
    For classification, you can stratify the split to preserve class proportions.

    pin_memory defaults to True when CUDA is available.
    """
    torch, _, _, TensorDataset, DataLoader = _check_torch()

    X_arr, y_arr = _ensure_numpy_Xy(X_train, y_train)

    if X_val is not None and y_val is not None:
        Xv, yv = _ensure_numpy_Xy(X_val, y_val)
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


# -------------------------
# AMP helpers (new + legacy)
# -------------------------
def _amp_tools():
    torch, *_ = _check_torch()
    # Prefer torch.amp (newer), fallback to torch.cuda.amp (older)
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.autocast, torch.amp.GradScaler
    return torch.cuda.amp.autocast, torch.cuda.amp.GradScaler


# -------------------------
# Core training loops
# -------------------------
def train_nn_regressor(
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
) -> Tuple[Any, pd.DataFrame]:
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

        for Xb, yb in train_loader:
            Xb = Xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=dev.type, enabled=amp_enabled):
                pred = model(Xb)
                if pred.ndim == 2 and pred.shape[1] == 1:
                    pred = pred.squeeze(1)
                loss = criterion(pred, yb)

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

            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb = Xb.to(dev, non_blocking=True)
                    yb = yb.to(dev, non_blocking=True)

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


def train_nn_classifier(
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


# -------------------------
# Prediction helpers
# -------------------------
def predict_nn(
    model: Any,
    X: ArrayLike,
    batch_size: int = 256,
    device: Optional[str] = None,
    use_amp: bool = True,
) -> np.ndarray:
    torch, _, _, TensorDataset, DataLoader = _check_torch()

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()

    X_arr = _to_numpy(X).astype(np.float32, copy=False)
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
) -> np.ndarray:
    torch, _, F, TensorDataset, DataLoader = _check_torch()

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()

    X_arr = _to_numpy(X).astype(np.float32, copy=False)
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
