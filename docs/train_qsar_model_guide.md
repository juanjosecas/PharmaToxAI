# train_qsar_model: Advanced QSAR Model Training

## Overview

The `train_qsar_model` function is an advanced QSAR/Toxicology modeling utility that implements automatic preprocessing, intelligent scaler selection, target transformation, and optional feature selection.

## Key Features

### 1. **Automatic Scaler Selection (Kurtosis-Based)**
- Analyzes feature kurtosis to detect outliers
- **RobustScaler**: Used when avg kurtosis > 3 (heavy tails/outliers)
- **StandardScaler**: Used for normal-ish distributions
- Only applied to linear models (Lasso, SVR) - tree models don't need scaling

### 2. **Automatic Target Transformation**
Intelligently selects transformation based on target distribution:
- **PowerTransformer (Yeo-Johnson)**: When |skew| > 0.75 (strong skewness)
- **QuantileTransformer**: When N > 500 samples (large datasets)
- **PowerTransformer**: When range > 100 (extreme ranges)
- **None**: For mild conditions

### 3. **NaN Handling** - Automatically removes samples with NaN targets

### 4. **Variance Threshold Filtering** - Removes near-constant features

### 5. **Optional RFE** - Recursive Feature Elimination for feature selection

### 6. **GridSearchCV** - Automatic hyperparameter tuning

### 7. **Multiple Models** - XGBoost, RandomForest, Lasso, SVR

## Quick Start

```python
from pharmatoxai.training import train_qsar_model

# Basic usage
model = train_qsar_model(X_train, y_train, model_type='xgboost', tune=False)
y_pred = model.predict(X_test)

# With hyperparameter tuning
model = train_qsar_model(X_train, y_train, model_type='xgboost', tune=True)

# With feature selection
model = train_qsar_model(X_train, y_train, run_rfe=True, tune=True)
```

## Function Signature

```python
def train_qsar_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = 'xgboost',
    run_rfe: bool = False,
    tune: bool = True,
    random_state: int = 42
) -> Any
```

### Parameters

- **X** (pd.DataFrame): Feature matrix with descriptor/fingerprint columns
- **y** (pd.Series): Target variable (e.g., IC50, LD50, toxicity values)
- **model_type** (str): Algorithm - 'xgboost', 'random_forest', 'lasso', 'svr'
- **run_rfe** (bool): Enable Recursive Feature Elimination (default: False)
- **tune** (bool): Enable GridSearchCV hyperparameter tuning (default: True)
- **random_state** (int): Random seed for reproducibility (default: 42)

### Returns

- **GridSearchCV object** (if tune=True) or **Pipeline object** (if tune=False)

## Integration with PharmaToxAI Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import stdsmi
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import scaffold_split
from pharmatoxai.training import train_qsar_model
from pharmatoxai.evaluation import evaluate_model

# 1. Load and curate
df = load_data('data.csv')
df = stdsmi(df, smiles_col='SMILES')

# 2. Featurize
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')

# 3. Split
train_idx, test_idx, train_df, test_df = scaffold_split(df_feat, target_col='Activity')

# 4. Train with automatic preprocessing
X_train = train_df.drop(columns=['Activity'])
y_train = train_df['Activity']
model = train_qsar_model(X_train, y_train, model_type='xgboost', tune=True)

# 5. Evaluate
X_test = test_df.drop(columns=['Activity'])
y_test = test_df['Activity']
y_pred = model.predict(X_test)
metrics = evaluate_model(y_test, y_pred)
```

## Comparison with train_model

- **Old `train_model`**: Manual configuration, fixed QuantileTransformer, simpler
- **New `train_qsar_model`**: Automatic preprocessing, intelligent transformations, more robust

Both functions coexist for different use cases.
