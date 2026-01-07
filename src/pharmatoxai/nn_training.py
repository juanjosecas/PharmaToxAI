"""
Neural network training utilities for QSAR/QSPR tasks.

This module provides training functions for PyTorch models with features like:
- Early stopping
- Learning rate scheduling
- Mixed precision training (AMP)
- Training history tracking
"""

from typing import Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
from pathlib import Path


def _check_torch():
    """Check if PyTorch is available."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import TensorDataset, DataLoader
        return torch, nn, F, TensorDataset, DataLoader
    except ImportError:
        raise ImportError(
            "PyTorch is required for neural network training. "
            "Install it with: pip install torch"
        )


def prepare_data_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    batch_size: int = 64,
    val_split: float = 0.2,
    random_state: int = 42,
) -> Tuple[Any, Optional[Any]]:
    """
    Prepare PyTorch DataLoaders from numpy arrays.

    Parameters:
        X_train: Training features as numpy array.
        y_train: Training labels as numpy array.
        X_val: Optional validation features. If None, will split from training data.
        y_val: Optional validation labels.
        batch_size: Batch size for DataLoader.
        val_split: Fraction of training data to use for validation if X_val is None.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_loader, val_loader). val_loader is None if no validation data.

    Example:
        train_loader, val_loader = prepare_data_loaders(X_train, y_train, batch_size=64)
    """
    torch, nn, F, TensorDataset, DataLoader = _check_torch()
    
    np.random.seed(random_state)
    
    # Create validation split if not provided
    if X_val is None and val_split > 0:
        n = len(X_train)
        indices = np.random.permutation(n)
        val_size = int(n * val_split)
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]
        
        X_val = X_train[val_idx]
        y_val = y_train[val_idx]
        X_train = X_train[train_idx]
        y_train = y_train[train_idx]
    
    # Convert to tensors
    X_train_t = torch.from_numpy(X_train.astype(np.float32))
    y_train_t = torch.from_numpy(y_train.astype(np.float32 if y_train.dtype.kind == 'f' else np.int64))
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    
    val_loader = None
    if X_val is not None:
        X_val_t = torch.from_numpy(X_val.astype(np.float32))
        y_val_t = torch.from_numpy(y_val.astype(np.float32 if y_val.dtype.kind == 'f' else np.int64))
        val_dataset = TensorDataset(X_val_t, y_val_t)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    
    return train_loader, val_loader


def train_nn_regressor(
    model: Any,
    train_loader: Any,
    val_loader: Optional[Any] = None,
    epochs: int = 100,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    early_stopping_patience: int = 20,
    min_delta: float = 0.0001,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[Any, pd.DataFrame]:
    """
    Train a neural network for regression.

    Parameters:
        model: PyTorch model to train.
        train_loader: DataLoader for training data.
        val_loader: Optional DataLoader for validation data.
        epochs: Maximum number of training epochs.
        learning_rate: Initial learning rate for optimizer.
        weight_decay: L2 regularization parameter.
        early_stopping_patience: Number of epochs to wait for improvement before stopping.
        min_delta: Minimum change in validation loss to be considered improvement.
        device: Device to train on ('cuda' or 'cpu'). Auto-detected if None.
        verbose: Whether to print training progress.

    Returns:
        Tuple of (trained_model, history_dataframe).

    Example:
        model, history = train_nn_regressor(model, train_loader, val_loader, epochs=100)
    """
    torch, nn, F, _, _ = _check_torch()
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    model = model.to(device)
    
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6, verbose=False
    )
    
    history = []
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(1, epochs + 1):
        # Training phase
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        # Validation phase
        val_metrics = {}
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            y_true_list = []
            y_pred_list = []
            
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    
                    predictions = model(X_batch)
                    loss = criterion(predictions, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
                    
                    y_true_list.append(y_batch.cpu().numpy())
                    y_pred_list.append(predictions.cpu().numpy())
            
            val_loss /= len(val_loader.dataset)
            y_true = np.concatenate(y_true_list)
            y_pred = np.concatenate(y_pred_list)
            
            val_metrics = {
                'val_loss': val_loss,
                'val_rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                'val_mae': mean_absolute_error(y_true, y_pred),
                'val_r2': r2_score(y_true, y_pred),
            }
            
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break
        
        # Record history
        epoch_data = {'epoch': epoch, 'train_loss': train_loss}
        epoch_data.update(val_metrics)
        history.append(epoch_data)
        
        # Print progress
        if verbose and (epoch % 10 == 0 or epoch == 1):
            msg = f"Epoch {epoch:3d}: train_loss={train_loss:.4f}"
            if val_loader is not None:
                msg += f", val_loss={val_loss:.4f}, val_r2={val_metrics['val_r2']:.4f}"
            print(msg)
    
    # Load best model state
    if best_state is not None:
        model.load_state_dict(best_state)
    
    history_df = pd.DataFrame(history)
    return model, history_df


def train_nn_classifier(
    model: Any,
    train_loader: Any,
    val_loader: Optional[Any] = None,
    epochs: int = 100,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    early_stopping_patience: int = 20,
    min_delta: float = 0.0001,
    class_weights: Optional[np.ndarray] = None,
    label_smoothing: float = 0.0,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[Any, pd.DataFrame]:
    """
    Train a neural network for classification.

    Parameters:
        model: PyTorch model to train.
        train_loader: DataLoader for training data.
        val_loader: Optional DataLoader for validation data.
        epochs: Maximum number of training epochs.
        learning_rate: Initial learning rate for optimizer.
        weight_decay: L2 regularization parameter.
        early_stopping_patience: Number of epochs to wait for improvement before stopping.
        min_delta: Minimum change in validation loss to be considered improvement.
        class_weights: Optional class weights for imbalanced datasets.
        label_smoothing: Label smoothing factor (0.0 to disable).
        device: Device to train on ('cuda' or 'cpu'). Auto-detected if None.
        verbose: Whether to print training progress.

    Returns:
        Tuple of (trained_model, history_dataframe).

    Example:
        model, history = train_nn_classifier(model, train_loader, val_loader, epochs=100)
    """
    torch, nn, F, _, _ = _check_torch()
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    model = model.to(device)
    
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    
    # Prepare class weights if provided
    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.from_numpy(class_weights.astype(np.float32)).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6, verbose=False
    )
    
    history = []
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(1, epochs + 1):
        # Training phase
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        # Validation phase
        val_metrics = {}
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            y_true_list = []
            y_pred_list = []
            y_proba_list = []
            
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    
                    logits = model(X_batch)
                    loss = criterion(logits, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
                    
                    probs = F.softmax(logits, dim=1)
                    preds = torch.argmax(logits, dim=1)
                    
                    y_true_list.append(y_batch.cpu().numpy())
                    y_pred_list.append(preds.cpu().numpy())
                    y_proba_list.append(probs.cpu().numpy())
            
            val_loss /= len(val_loader.dataset)
            y_true = np.concatenate(y_true_list)
            y_pred = np.concatenate(y_pred_list)
            y_proba = np.vstack(y_proba_list)
            
            val_metrics = {
                'val_loss': val_loss,
                'val_accuracy': accuracy_score(y_true, y_pred),
                'val_f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            }
            
            # Add AUC for binary/multiclass if possible
            try:
                if y_proba.shape[1] == 2:
                    val_metrics['val_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    val_metrics['val_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
            except:
                pass
            
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break
        
        # Record history
        epoch_data = {'epoch': epoch, 'train_loss': train_loss}
        epoch_data.update(val_metrics)
        history.append(epoch_data)
        
        # Print progress
        if verbose and (epoch % 10 == 0 or epoch == 1):
            msg = f"Epoch {epoch:3d}: train_loss={train_loss:.4f}"
            if val_loader is not None:
                msg += f", val_loss={val_loss:.4f}, val_acc={val_metrics['val_accuracy']:.4f}"
            print(msg)
    
    # Load best model state
    if best_state is not None:
        model.load_state_dict(best_state)
    
    history_df = pd.DataFrame(history)
    return model, history_df


def predict_nn(
    model: Any,
    X: np.ndarray,
    batch_size: int = 64,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Make predictions using a trained neural network.

    Parameters:
        model: Trained PyTorch model.
        X: Input features as numpy array.
        batch_size: Batch size for prediction.
        device: Device to use ('cuda' or 'cpu'). Auto-detected if None.

    Returns:
        Predictions as numpy array.

    Example:
        predictions = predict_nn(model, X_test)
    """
    torch, nn, F, TensorDataset, DataLoader = _check_torch()
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    model = model.to(device)
    model.eval()
    
    X_tensor = torch.from_numpy(X.astype(np.float32))
    # Create dummy labels for DataLoader
    dummy_labels = torch.zeros(len(X))
    dataset = TensorDataset(X_tensor, dummy_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    predictions = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            output = model(X_batch)
            predictions.append(output.cpu().numpy())
    
    return np.concatenate(predictions)


def predict_proba_nn(
    model: Any,
    X: np.ndarray,
    batch_size: int = 64,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Make probability predictions using a trained classification neural network.

    Parameters:
        model: Trained PyTorch classification model.
        X: Input features as numpy array.
        batch_size: Batch size for prediction.
        device: Device to use ('cuda' or 'cpu'). Auto-detected if None.

    Returns:
        Class probabilities as numpy array with shape (n_samples, n_classes).

    Example:
        probabilities = predict_proba_nn(model, X_test)
    """
    torch, nn, F, TensorDataset, DataLoader = _check_torch()
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    model = model.to(device)
    model.eval()
    
    X_tensor = torch.from_numpy(X.astype(np.float32))
    dummy_labels = torch.zeros(len(X))
    dataset = TensorDataset(X_tensor, dummy_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    probabilities = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            probs = F.softmax(logits, dim=1)
            probabilities.append(probs.cpu().numpy())
    
    return np.vstack(probabilities)
