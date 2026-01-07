# Deep Learning for QSAR/QSPR - PharmaToxAI

This notebook demonstrates how to use neural network models for molecular property prediction using PharmaToxAI's deep learning modules.

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import accuracy_score, f1_score, classification_report

# PharmaToxAI imports
import pharmatoxai as ptx
```

## Example 1: Regression with MLP

```python
# Generate synthetic data for demonstration
from sklearn.datasets import make_regression
X, y = make_regression(n_samples=500, n_features=100, n_informative=50, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create MLP regressor
model = ptx.create_mlp_regressor(
    input_dim=X_train.shape[1],
    hidden_layers=(128, 64),
    dropout=0.3,
    use_batch_norm=True
)

# Prepare data loaders
train_loader, val_loader = ptx.prepare_data_loaders(
    X_train, y_train, batch_size=32, val_split=0.2
)

# Train model
model, history = ptx.train_nn_regressor(
    model, train_loader, val_loader,
    epochs=100, learning_rate=0.001,
    early_stopping_patience=15
)

# Predict and evaluate
y_pred = ptx.predict_nn(model, X_test)
print(f"R²: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
```

## Example 2: Classification with MLP

```python
# Generate synthetic classification data
from sklearn.datasets import make_classification
X_c, y_c = make_classification(n_samples=500, n_features=100, n_classes=2, random_state=42)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_c, y_c, test_size=0.2, random_state=42)

# Create MLP classifier
model_c = ptx.create_mlp_classifier(
    input_dim=X_train_c.shape[1],
    num_classes=2,
    hidden_layers=(128, 64),
    dropout=0.3
)

# Prepare data and train
train_loader_c, val_loader_c = ptx.prepare_data_loaders(
    X_train_c, y_train_c, batch_size=32, val_split=0.2
)

model_c, history_c = ptx.train_nn_classifier(
    model_c, train_loader_c, val_loader_c,
    epochs=100, learning_rate=0.001
)

# Predict and evaluate
y_pred_proba = ptx.predict_proba_nn(model_c, X_test_c)
y_pred_c = np.argmax(y_pred_proba, axis=1)
print(f"Accuracy: {accuracy_score(y_test_c, y_pred_c):.4f}")
```

## Integration with Molecular Descriptors

```python
# Example workflow with molecular data (pseudocode):
# 1. Load and curate
# df = ptx.load_data("dataset.csv")
# df = ptx.stdsmi(df, smiles_col="SMILES")
#
# 2. Generate descriptors
# df_feat = ptx.generate_fingerprints_dataframe(df, smiles_col="SMILES_clean")
#
# 3. Split data
# train_idx, test_idx, train_df, test_df = ptx.scaffold_split(df_feat, target_col="activity")
#
# 4. Train neural network
# model = ptx.create_mlp_regressor(input_dim=train_df.shape[1]-1)
# train_loader, val_loader = ptx.prepare_data_loaders(X_train, y_train)
# model, history = ptx.train_nn_regressor(model, train_loader, val_loader)
```

