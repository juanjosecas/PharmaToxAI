"""
Neural network model architectures for QSAR/QSPR tasks.

This module provides simple, configurable neural network architectures
for both regression and classification tasks using PyTorch.
Models are designed to work with molecular descriptors (fingerprints, continuous features).
"""

import numpy as np
from copy import deepcopy
from typing import Any, Dict, Tuple, Optional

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


QSAR_NN_CONFIGS: Dict[str, Dict[str, Any]] = {
    "fast_baseline": {
        "hidden_layers": (128, 64),
        "dropout": 0.2,
        "use_batch_norm": True,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "epochs": 80,
        "early_stopping_patience": 12,
        "clip_grad_norm": 5.0,
        "description": "Quick baseline for small/medium descriptor tables.",
    },
    "small_qsar": {
        "hidden_layers": (128, 64, 32),
        "dropout": 0.35,
        "use_batch_norm": True,
        "learning_rate": 7e-4,
        "weight_decay": 5e-4,
        "batch_size": 32,
        "epochs": 160,
        "early_stopping_patience": 25,
        "clip_grad_norm": 3.0,
        "description": "Regularized setup for small QSAR datasets.",
    },
    "medium_qsar": {
        "hidden_layers": (256, 128),
        "dropout": 0.3,
        "use_batch_norm": True,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "epochs": 150,
        "early_stopping_patience": 20,
        "clip_grad_norm": 5.0,
        "description": "Default balanced setup for tabular molecular descriptors.",
    },
    "large_fingerprint": {
        "hidden_layers": (512, 256, 128),
        "dropout": 0.4,
        "use_batch_norm": True,
        "learning_rate": 7e-4,
        "weight_decay": 2e-4,
        "batch_size": 128,
        "epochs": 180,
        "early_stopping_patience": 25,
        "clip_grad_norm": 5.0,
        "description": "Wider MLP for fingerprints or many sparse features.",
    },
    "high_regularization": {
        "hidden_layers": (256, 128, 64),
        "dropout": 0.5,
        "use_batch_norm": True,
        "learning_rate": 5e-4,
        "weight_decay": 1e-3,
        "batch_size": 32,
        "epochs": 220,
        "early_stopping_patience": 35,
        "clip_grad_norm": 2.0,
        "description": "Conservative option for noisy endpoints or overfitting.",
    },
}


def get_qsar_nn_configs(include_description: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Return ready-to-use neural-network configurations for QSAR/QSPR.

    The returned dictionaries can be passed directly to train_nn_regression()
    or train_nn_classification(), optionally overriding task-specific fields.
    """
    configs = deepcopy(QSAR_NN_CONFIGS)
    if not include_description:
        for config in configs.values():
            config.pop("description", None)
    return configs


def get_qsar_nn_config(name: str = "medium_qsar", **overrides: Any) -> Dict[str, Any]:
    """
    Return one QSAR neural-network configuration with optional overrides.

    Example:
        cfg = get_qsar_nn_config("small_qsar", epochs=300)
        artifact = train_nn_regression(X, y, **cfg)
    """
    if name not in QSAR_NN_CONFIGS:
        valid = ", ".join(sorted(QSAR_NN_CONFIGS))
        raise ValueError(f"Unknown QSAR NN config: {name}. Valid options: {valid}")

    config = deepcopy(QSAR_NN_CONFIGS[name])
    config.pop("description", None)
    config.update(overrides)
    return config


def get_qsar_nn_model_kwargs(name: str = "medium_qsar", **overrides: Any) -> Dict[str, Any]:
    """
    Return only the architecture kwargs accepted by create_mlp_* helpers.
    """
    config = get_qsar_nn_config(name, **overrides)
    return {
        "hidden_layers": config["hidden_layers"],
        "dropout": config["dropout"],
        "use_batch_norm": config["use_batch_norm"],
    }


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

        def forward(self, x, return_embeddings=False):
            if not return_embeddings:
                return self.net(x).squeeze(1)
            embedding = self.net[:-1](x)
            prediction = self.net[-1](embedding).squeeze(1)
            return prediction, embedding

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
