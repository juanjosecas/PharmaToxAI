"""
Neural network model architectures for QSAR/QSPR tasks.

This module provides simple, configurable neural network architectures
for both regression and classification tasks using PyTorch.
Models are designed to work with molecular descriptors (fingerprints, continuous features).
"""

import numpy as np
from typing import Tuple, Optional

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

def _check_torch():
    """Check if PyTorch is available and return the module."""
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError:
        raise ImportError(
            "PyTorch is required for neural network models. "
            "Install it with: pip install torch"
        )


def create_mlp_regressor(
    input_dim: int,
    hidden_layers: Tuple[int, ...] = (256, 128),
    dropout: float = 0.3,
    use_batch_norm: bool = True,
) -> "torch.nn.Module":
    """
    Create a Multi-Layer Perceptron (MLP) for regression tasks.

    Parameters:
        input_dim: Number of input features (e.g., fingerprint size or descriptor count).
        hidden_layers: Tuple of hidden layer sizes. Default is (256, 128).
        dropout: Dropout probability for regularization. Set to 0.0 to disable.
        use_batch_norm: Whether to use batch normalization after each hidden layer.

    Returns:
        PyTorch nn.Module representing the MLP regressor.

    Example:
        model = create_mlp_regressor(input_dim=2048, hidden_layers=(256, 128), dropout=0.3)
    """
    torch, nn = _check_torch()

    class MLPRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            prev_dim = input_dim

            for hidden_dim in hidden_layers:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                prev_dim = hidden_dim

            layers.append(nn.Linear(prev_dim, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(1)

    return MLPRegressor()


def create_mlp_classifier(
    input_dim: int,
    num_classes: int,
    hidden_layers: Tuple[int, ...] = (256, 128),
    dropout: float = 0.3,
    use_batch_norm: bool = True,
) -> "torch.nn.Module":
    """
    Create a Multi-Layer Perceptron (MLP) for classification tasks.

    Parameters:
        input_dim: Number of input features (e.g., fingerprint size or descriptor count).
        num_classes: Number of output classes.
        hidden_layers: Tuple of hidden layer sizes. Default is (256, 128).
        dropout: Dropout probability for regularization. Set to 0.0 to disable.
        use_batch_norm: Whether to use batch normalization after each hidden layer.

    Returns:
        PyTorch nn.Module representing the MLP classifier (outputs logits).

    Example:
        model = create_mlp_classifier(input_dim=2048, num_classes=2, hidden_layers=(256, 128))
    """
    torch, nn = _check_torch()

    class MLPClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            prev_dim = input_dim

            for hidden_dim in hidden_layers:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                prev_dim = hidden_dim

            layers.append(nn.Linear(prev_dim, num_classes))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    return MLPClassifier()
