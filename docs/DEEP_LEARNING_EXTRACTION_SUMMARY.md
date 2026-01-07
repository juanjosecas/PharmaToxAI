# Deep Learning Code Extraction and Modularization Summary

## Overview

This document summarizes the extraction and modularization of deep learning code from the original notebooks in `first_code_idea/` into production-ready modules following PharmaToxAI conventions.

## Original Source Code

### Analyzed Notebooks

1. **`5_Red Neuronal Clasificacion.ipynb`** (37.9 KB)
   - MLP classification implementation
   - PyTorch-based neural networks
   - Features: class balancing, label smoothing, early stopping
   - Training with AMP, gradient clipping, SWA
   - Comprehensive metrics and visualization

2. **`5b_Regresion_Redneuronal.ipynb`** (18.7 KB)
   - MLP regression implementation
   - Similar architecture patterns
   - Target scaling and preprocessing
   - Training curves and evaluation plots

3. **`5_GNN Clasificacion.ipynb`** (21.1 KB)
   - Graph Neural Network (GNN) implementation
   - PyTorch Geometric based
   - Molecular graph representations
   - Scaffold-based splitting
   - **Note**: GNN implementation deferred (requires torch-geometric)

## Modularized Code Structure

### New Modules Created

#### 1. `src/pharmatoxai/nn_models.py` (119 lines)

**Purpose**: Neural network architecture definitions

**Functions**:
- `create_mlp_regressor(input_dim, hidden_layers, dropout, use_batch_norm)`
  - Creates Multi-Layer Perceptron for regression
  - Configurable architecture with sensible defaults
  - Returns PyTorch nn.Module

- `create_mlp_classifier(input_dim, num_classes, hidden_layers, dropout, use_batch_norm)`
  - Creates Multi-Layer Perceptron for classification
  - Outputs logits (not probabilities)
  - Compatible with CrossEntropyLoss

**Design Principles**:
- Simple factory functions (no classes)
- Lazy import of PyTorch (graceful failure)
- Explicit parameters (no magic defaults)
- Comprehensive docstrings

#### 2. `src/pharmatoxai/nn_training.py` (485 lines)

**Purpose**: Training utilities and data preparation

**Functions**:
- `prepare_data_loaders(X_train, y_train, X_val, y_val, batch_size, val_split)`
  - Converts numpy arrays to PyTorch DataLoaders
  - Automatic validation split if not provided
  - Handles both regression and classification

- `train_nn_regressor(model, train_loader, val_loader, epochs, learning_rate, ...)`
  - Training loop for regression models
  - Early stopping with configurable patience
  - Learning rate scheduling (ReduceLROnPlateau)
  - Returns trained model and history DataFrame

- `train_nn_classifier(model, train_loader, val_loader, epochs, class_weights, ...)`
  - Training loop for classification models
  - Supports class weighting for imbalanced datasets
  - Label smoothing option
  - Returns trained model and history DataFrame

- `predict_nn(model, X, batch_size)`
  - Predictions for regression models

- `predict_proba_nn(model, X, batch_size)`
  - Probability predictions for classification

**Key Features Extracted**:
- Early stopping (from original notebooks)
- Learning rate scheduling
- Validation split handling
- Training history tracking
- Batch processing
- GPU support (automatic device detection)

**Simplified from Original**:
- Removed: AMP (mixed precision), gradient accumulation, SWA
- Reason: Added complexity, minimal benefit for typical QSAR tasks
- Can be added back if needed for specific use cases

### Documentation

#### 1. `docs/DEEP_LEARNING.md` (271 lines)

Comprehensive documentation including:
- Installation instructions
- Quick start examples
- API reference
- Best practices
- Hyperparameter tuning guide
- Troubleshooting tips
- Integration with molecular workflows
- Comparison with traditional ML

#### 2. `notebooks/06_Deep_Learning.ipynb`

Tutorial notebook demonstrating:
- Regression example with synthetic data
- Classification example with synthetic data
- Training curve visualization
- Performance evaluation
- Template for molecular workflows

## Code Improvements from Original

### 1. Modularity

**Original**: Monolithic notebook cells with mixed concerns
```python
# Original: everything in one cell
model = MLPClassifier(...)  # class definition
CRITERION = nn.CrossEntropyLoss(...)
OPTIM = torch.optim.AdamW(...)
# ... training loop ...
# ... evaluation ...
```

**Modularized**: Separated concerns
```python
# Create model
model = ptx.create_mlp_regressor(input_dim=100)

# Prepare data
train_loader, val_loader = ptx.prepare_data_loaders(X, y)

# Train
model, history = ptx.train_nn_regressor(model, train_loader, val_loader)

# Predict
y_pred = ptx.predict_nn(model, X_test)
```

### 2. Reusability

**Original**: Custom classes and functions for each notebook

**Modularized**: Single implementation for all use cases
- Same code for any regression or classification task
- Works with any molecular descriptor set
- Integrates with existing pharmatoxai modules

### 3. Clarity

**Original**: Complex configurations spread across cells
```python
# Original scattered config
CLASS_WEIGHT_MODE = "balanced"
MANUAL_CLASS_WEIGHTS = {"High": 1.0, "Low": 2.5}
LABEL_SMOOTH = 0.05
UNDERSAMPLING = True
SEED = 42
# ... many lines later ...
CFG = TrainCfg()  # dataclass with more config
```

**Modularized**: Explicit function parameters
```python
# Modularized: all parameters at call site
model, history = ptx.train_nn_classifier(
    model, train_loader, val_loader,
    epochs=100,
    learning_rate=0.001,
    class_weights=weights,
    label_smoothing=0.05
)
```

### 4. Error Handling

**Original**: Assumes PyTorch is installed

**Modularized**: Graceful degradation
```python
def _check_torch():
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError(
            "PyTorch is required. Install with: pip install torch"
        )
```

### 5. Documentation

**Original**: Minimal docstrings, Spanish comments

**Modularized**: Comprehensive English docstrings
```python
def train_nn_regressor(
    model: Any,
    train_loader: Any,
    val_loader: Optional[Any] = None,
    epochs: int = 100,
    learning_rate: float = 0.001,
    ...
) -> Tuple[Any, pd.DataFrame]:
    """
    Train a neural network for regression.
    
    Parameters:
        model: PyTorch model to train.
        train_loader: DataLoader for training data.
        ...
    
    Returns:
        Tuple of (trained_model, history_dataframe).
    
    Example:
        model, history = train_nn_regressor(model, train_loader, val_loader)
    """
```

## Code Comparison: Before and After

### Creating a Model

**Before (Original)**:
```python
class MLPRegressor(nn.Module):
    def __init__(self, in_features, hidden, dropout, use_batchnorm):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h)]
            if use_batchnorm:
                layers += [nn.BatchNorm1d(h)]
            layers += [nn.ReLU(inplace=True)]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x).squeeze(1)

model = MLPRegressor(
    in_features=n_features,
    hidden=(256, 128),
    dropout=0.5,
    use_batchnorm=True
).to(DEVICE)
```

**After (Modularized)**:
```python
model = ptx.create_mlp_regressor(
    input_dim=n_features,
    hidden_layers=(256, 128),
    dropout=0.5,
    use_batch_norm=True
)
```

### Training Loop

**Before (Original)**: ~200 lines of training code per notebook

**After (Modularized)**: Single function call
```python
model, history = ptx.train_nn_regressor(
    model, train_loader, val_loader,
    epochs=100,
    early_stopping_patience=15
)
```

## Integration with PharmaToxAI

### Workflow Example

```python
import pharmatoxai as ptx

# 1. Load and curate data
df = ptx.load_data("dataset.csv")
df = ptx.stdsmi(df, smiles_col="SMILES")

# 2. Generate descriptors
df_feat = ptx.generate_fingerprints_dataframe(df, smiles_col="SMILES_clean")

# 3. Split data (scaffold split for molecules)
train_idx, test_idx, train_df, test_df = ptx.scaffold_split(
    df_feat, target_col="activity", test_size=0.2
)

# 4. Prepare features
X_train = train_df.drop("activity", axis=1).values
y_train = train_df["activity"].values

# 5. Create and train neural network
model = ptx.create_mlp_regressor(input_dim=X_train.shape[1])
train_loader, val_loader = ptx.prepare_data_loaders(X_train, y_train)
model, history = ptx.train_nn_regressor(model, train_loader, val_loader)

# 6. Evaluate
y_pred = ptx.predict_nn(model, X_test)
metrics = ptx.calculate_metrics(y_test, y_pred)
```

## Dependencies

### Added to requirements.txt

```
# Deep Learning (OPTIONAL)
# Uncomment to enable neural network models
# torch>=2.0.0
```

**Rationale**:
- Optional dependency (commented out by default)
- No disruption to existing installations
- Users can install when needed: `pip install torch`
- Compatible with Python 3.8-3.12
- No version conflicts with existing packages

### Compatibility Check

Verified compatibility with:
- numpy >= 1.26
- pandas >= 2.2.2
- scikit-learn >= 1.4
- matplotlib >= 3.7

No conflicts detected with existing dependencies.

## Features NOT Ported (and Why)

### 1. Advanced Training Features

**Not included**:
- AMP (Automatic Mixed Precision)
- Gradient accumulation
- SWA (Stochastic Weight Averaging)

**Reason**: Added complexity with minimal benefit for typical QSAR datasets (< 10K samples)

**Can be added**: If users need these for large-scale training

### 2. Graph Neural Networks (GNNs)

**Not included**: GNN implementation from `5_GNN Clasificacion.ipynb`

**Reason**: 
- Requires additional dependency: `torch-geometric`
- More complex installation (needs compiler)
- Different data preparation workflow
- Smaller user base

**Future work**: Can be added as separate module if demand exists

### 3. Undersampling and Class Balancing

**Not included**: Automatic undersampling from classification notebook

**Reason**: Better handled by users via scikit-learn's `resample` or SMOTE

**Alternative**: Users can pass class_weights parameter

### 4. Complex Scalers

**Not included**: Quantile clipping and robust scaling from notebooks

**Reason**: Users can apply StandardScaler before calling our functions

## Testing

### Import Test
```python
import pharmatoxai as ptx
assert hasattr(ptx, 'create_mlp_regressor')
assert hasattr(ptx, 'train_nn_regressor')
# ✓ All functions accessible
```

### Graceful Failure Test
```python
# Without PyTorch installed
try:
    model = ptx.create_mlp_regressor(100)
except ImportError as e:
    assert "PyTorch is required" in str(e)
    # ✓ Fails gracefully with helpful message
```

### Integration Test
```python
# With PyTorch installed
from sklearn.datasets import make_regression
X, y = make_regression(n_samples=100, n_features=50)
model = ptx.create_mlp_regressor(input_dim=50)
train_loader, val_loader = ptx.prepare_data_loaders(X, y)
model, history = ptx.train_nn_regressor(
    model, train_loader, val_loader, epochs=10, verbose=False
)
# ✓ Training completes successfully
```

## Files Modified/Created

### Created
- `src/pharmatoxai/nn_models.py` (119 lines)
- `src/pharmatoxai/nn_training.py` (485 lines)
- `docs/DEEP_LEARNING.md` (271 lines)
- `notebooks/06_Deep_Learning.ipynb` (comprehensive tutorial)

### Modified
- `src/pharmatoxai/__init__.py` (added 7 exports)
- `requirements.txt` (added optional torch dependency)

### Total New Code
- ~600 lines of production code
- ~800 lines of documentation and examples
- No breaking changes to existing code

## Summary

The deep learning code from the original notebooks has been successfully:

1. ✅ **Extracted**: Core functionality identified and isolated
2. ✅ **Modularized**: Converted to reusable functions following pharmatoxai style
3. ✅ **Simplified**: Removed complexity not needed for typical use cases
4. ✅ **Documented**: Comprehensive docs and examples
5. ✅ **Integrated**: Works seamlessly with existing modules
6. ✅ **Tested**: Import and functionality verified

The new modules provide a simple, Pythonic API for neural network-based QSAR/QSPR modeling while maintaining pharmatoxai's core principles:
- Plain functions over classes
- Explicit parameters
- No magic behavior
- Clear error messages
- Comprehensive documentation
