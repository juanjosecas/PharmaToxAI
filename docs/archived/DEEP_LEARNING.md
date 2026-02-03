# Deep Learning Module for PharmaToxAI

## Overview

The deep learning module provides neural network models for QSAR/QSPR tasks, integrated seamlessly with the existing PharmaToxAI workflow.

## Installation

Deep learning support requires PyTorch:

```bash
pip install torch
```

For GPU support, install the appropriate CUDA version:

```bash
# For CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Modules

### `pharmatoxai.nn_models`

Provides neural network architectures:

- `create_mlp_regressor()` - Multi-Layer Perceptron for regression
- `create_mlp_classifier()` - Multi-Layer Perceptron for classification

### `pharmatoxai.nn_training`

Provides training utilities:

- `prepare_data_loaders()` - Convert numpy arrays to PyTorch DataLoaders
- `train_nn_regressor()` - Train regression models with early stopping
- `train_nn_classifier()` - Train classification models with early stopping
- `predict_nn()` - Make predictions with trained models
- `predict_proba_nn()` - Get class probabilities for classification

## Features

- **Simple API**: Follows pharmatoxai conventions with plain functions
- **Automatic GPU support**: Uses CUDA when available
- **Early stopping**: Prevents overfitting with configurable patience
- **Learning rate scheduling**: Reduces LR on plateau
- **Batch normalization**: Optional layer normalization
- **Dropout regularization**: Configurable dropout rates
- **Training history**: Returns pandas DataFrame with metrics

## Quick Start

### Regression Example

```python
import pharmatoxai as ptx
import numpy as np

# Prepare data
X_train, y_train = ...  # Your training data
X_test, y_test = ...    # Your test data

# Create model
model = ptx.create_mlp_regressor(
    input_dim=X_train.shape[1],
    hidden_layers=(128, 64),
    dropout=0.3,
    use_batch_norm=True
)

# Prepare data loaders
train_loader, val_loader = ptx.prepare_data_loaders(
    X_train, y_train,
    batch_size=32,
    val_split=0.2
)

# Train model
model, history = ptx.train_nn_regressor(
    model,
    train_loader,
    val_loader,
    epochs=100,
    learning_rate=0.001,
    early_stopping_patience=15
)

# Make predictions
y_pred = ptx.predict_nn(model, X_test)
```

### Classification Example

```python
import pharmatoxai as ptx

# Prepare data
X_train, y_train = ...  # Your training data (labels as integers)
num_classes = len(np.unique(y_train))

# Create model
model = ptx.create_mlp_classifier(
    input_dim=X_train.shape[1],
    num_classes=num_classes,
    hidden_layers=(128, 64),
    dropout=0.3
)

# Prepare and train
train_loader, val_loader = ptx.prepare_data_loaders(X_train, y_train)
model, history = ptx.train_nn_classifier(
    model, train_loader, val_loader, epochs=100
)

# Predict probabilities
y_proba = ptx.predict_proba_nn(model, X_test)
y_pred = np.argmax(y_proba, axis=1)
```

### Integration with Molecular Workflows

```python
import pharmatoxai as ptx

# 1. Load and curate molecular data
df = ptx.load_data("dataset.csv")
df = ptx.stdsmi(df, smiles_col="SMILES")

# 2. Generate molecular fingerprints
df_feat = ptx.generate_fingerprints_dataframe(
    df, smiles_col="SMILES_clean", radius=2, n_bits=2048
)

# 3. Split using scaffold split (recommended for molecules)
train_idx, test_idx, train_df, test_df = ptx.scaffold_split(
    df_feat, target_col="activity", test_size=0.2
)

# 4. Prepare features and target
X_train = train_df.drop("activity", axis=1).values
y_train = train_df["activity"].values
X_test = test_df.drop("activity", axis=1).values
y_test = test_df["activity"].values

# 5. Train neural network
model = ptx.create_mlp_regressor(input_dim=X_train.shape[1])
train_loader, val_loader = ptx.prepare_data_loaders(X_train, y_train)
model, history = ptx.train_nn_regressor(model, train_loader, val_loader)

# 6. Evaluate
y_pred = ptx.predict_nn(model, X_test)
metrics = ptx.calculate_metrics(y_test, y_pred)
print(metrics)
```

## Architecture Details

### MLP Regressor

Default architecture for regression:
```
Input → Linear → BatchNorm → ReLU → Dropout →
       Linear → BatchNorm → ReLU → Dropout →
       Linear → Output (1 unit)
```

### MLP Classifier

Default architecture for classification:
```
Input → Linear → BatchNorm → ReLU → Dropout →
       Linear → BatchNorm → ReLU → Dropout →
       Linear → Output (num_classes units, logits)
```

## Hyperparameter Tuning

Key parameters to tune:

1. **Architecture**:
   - `hidden_layers`: Tuple of layer sizes, e.g., `(256, 128, 64)`
   - `dropout`: Dropout rate (0.0-0.5), higher for more regularization

2. **Training**:
   - `learning_rate`: Initial LR (typical: 0.0001-0.01)
   - `weight_decay`: L2 regularization (typical: 0.0001-0.001)
   - `batch_size`: Batch size (typical: 16-128)

3. **Early stopping**:
   - `early_stopping_patience`: Epochs to wait (typical: 10-30)
   - `min_delta`: Minimum improvement threshold

## Best Practices

1. **Feature scaling**: Neural networks benefit from standardized inputs
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   X_train_scaled = scaler.fit_transform(X_train)
   X_test_scaled = scaler.transform(X_test)
   ```

2. **Architecture selection**:
   - Start with 2 hidden layers: `(256, 128)` or `(128, 64)`
   - Increase for complex problems, decrease for small datasets
   - More layers ≠ better performance

3. **Regularization**:
   - Use dropout=0.3-0.5 for small datasets
   - Use weight_decay=0.0001-0.001
   - Enable batch normalization for stability

4. **Data requirements**:
   - Minimum ~200-500 samples for meaningful training
   - More samples → deeper networks possible
   - For small datasets, prefer traditional ML (RF, XGBoost)

5. **Comparison with traditional ML**:
   - Neural networks excel with large datasets (>1000 samples)
   - For small datasets, compare with `ptx.train_model()` first
   - Neural networks work well with raw descriptors/fingerprints

## Limitations

1. **No automatic feature selection**: Use all input features
2. **Requires more data**: Typically needs more samples than RF/XGBoost
3. **Less interpretable**: Black-box models
4. **Longer training time**: Especially without GPU

## Performance Tips

1. **Use GPU**: 10-100x speedup for large models
2. **Batch size**: Larger batches (64-128) train faster on GPU
3. **Early stopping**: Saves time, prevents overfitting
4. **Val split**: Use 10-20% for validation during training

## Troubleshooting

### Model not learning (flat loss curve)

- Increase learning rate (try 0.01)
- Check data scaling (use StandardScaler)
- Verify labels are correct
- Reduce model complexity

### Overfitting (val loss increasing)

- Increase dropout (0.4-0.5)
- Increase weight_decay (0.001)
- Reduce model size (fewer/smaller hidden layers)
- Get more training data

### Poor test performance

- Check for data leakage
- Use scaffold split for molecules
- Verify feature consistency train/test
- Try traditional ML models for comparison

## Related Documentation

- Tutorial notebook: `notebooks/06_Deep_Learning.ipynb`
- Original code: `first_code_idea/5_Red Neuronal Clasificacion.ipynb`
- API reference: See docstrings in `nn_models.py` and `nn_training.py`

## Citation

If you use the deep learning module in your research, please cite PharmaToxAI and PyTorch.
