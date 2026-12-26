# Model Persistence Module

## Overview

The `model_persistence` module provides a comprehensive solution for saving and loading trained QSAR/QSPR models with all necessary artifacts for reproducibility and deployment.

## Key Features

- **Complete Model Persistence**: Save models with training/test data, preprocessing artifacts, cross-validation results, and applicability domain information
- **Auto-detection**: Automatically detects task type (regression/classification)
- **Metadata Tracking**: Stores comprehensive metadata including library versions, model parameters, and feature names
- **Pipeline Support**: Save and load complete sklearn pipelines
- **Model Management**: List, export summaries, and delete saved models
- **Compression**: Optional zip compression for model artifacts
- **Reproducibility**: Ensures all information needed to reproduce results is saved

## Installation

No additional dependencies are required for the default persistence workflow. ONNX export is optional:

```bash
pip install "pharmatoxai[onnx]"
```

## Quick Start

### Saving a Model

```python
from pharmatoxai import train_regression_model, save_model
import pandas as pd

# Train your model
model = train_regression_model(X_train, y_train, model_type='xgboost')

# Save the complete experiment
saved_files = save_model(
    model=model,
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    output_path='models',
    model_name='my_qsar_model',
    metadata={'endpoint': 'pIC50', 'notes': 'XGBoost with Morgan FPs'}
)
```

### Loading a Model

```python
from pharmatoxai import load_model

# Load the saved model
loaded = load_model('models/my_qsar_model', load_data=True)

# Access components
model = loaded['model']
X_test = loaded['X_test']
y_test = loaded['y_test']
metadata = loaded['metadata']

# Make predictions
predictions = model.predict(X_test)
```

## Complete API Reference

### save_model()

Save a complete trained model with all artifacts.

**Parameters:**
- `model` (Any): Trained model (sklearn-compatible estimator or wrapped classifier)
- `X_train` (pd.DataFrame): Training feature matrix
- `X_test` (pd.DataFrame): Test feature matrix
- `y_train` (pd.Series): Training target
- `y_test` (pd.Series): Test target
- `output_path` (str): Directory where the model will be saved
- `model_name` (str, optional): Name for the saved model (auto-generated if None)
- `scaler` (Any, optional): Fitted preprocessing scaler
- `cv_results` (Dict, optional): Cross-validation results dictionary
- `ad_flags` (pd.DataFrame, optional): Applicability domain flags for test set
- `ad_thresholds` (Dict, optional): AD thresholds calibrated on training set
- `feature_names` (list, optional): List of feature names
- `metadata` (Dict[str, Any], optional): Additional metadata to store
- `compress` (bool): If True, compress to zip file (default: False)
- `task_type` (str, optional): 'regression' or 'classification' (auto-detected if None)

**Returns:**
- `Dict[str, str]`: Dictionary with paths of all saved files

**Additional export parameters:**
- `output_format` (`str`, optional): `None` preserves the current behavior. Set `"onnx"` to save the normal PharmaToxAI artifacts plus `model.onnx`.
- `onnx_target_opset` (`int`, optional): Explicit ONNX opset. If omitted, `skl2onnx` selects its supported default.

With `output_format="onnx"`, PharmaToxAI always keeps `model.pkl`. If a separate fitted `scaler` is supplied, it is included in the exported ONNX graph unless that same scaler is already part of the sklearn pipeline.

```python
saved = save_model(
    model=model,
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    output_path="models",
    model_name="toxicity_model",
    scaler=scaler,
    output_format="onnx",
)

print(saved["model"])  # models/toxicity_model/model.pkl
print(saved["onnx"])   # models/toxicity_model/model.onnx
```

ONNX export currently expects a numeric feature matrix and depends on converter support in `skl2onnx`. Unsupported estimators continue to work with the normal PharmaToxAI persistence format.

**Example:**
```python
saved = save_model(
    model, X_train, X_test, y_train, y_test,
    output_path='models',
    model_name='toxicity_xgb_v1',
    scaler=scaler,
    cv_results=cv_results,
    metadata={
        'endpoint': 'LD50',
        'descriptor_type': 'Morgan FP',
        'n_bits': 2048,
        'radius': 2
    },
    compress=True
)
```

### load_model()

Load a saved model with optional artifacts.

**Parameters:**
- `model_path` (str): Path to the saved model directory
- `load_data` (bool): Load training/test data (default: True)
- `load_scaler` (bool): Load preprocessing scaler (default: True)
- `load_cv_results` (bool): Load CV results (default: False)
- `load_ad_info` (bool): Load AD information (default: False)
- `verbose` (bool): Print loading information (default: True)

**Returns:**
- `Dict[str, Any]`: Dictionary with loaded components

**Example:**
```python
# Load everything
loaded = load_model('models/toxicity_xgb_v1', load_data=True, load_ad_info=True)

# Load only model and metadata (faster)
loaded = load_model('models/toxicity_xgb_v1', load_data=False, verbose=False)
```



### save_model_package() / load_model_package()

Package a complete saved-model directory into one portable PharmaToxAI pickle bundle and restore it later.

```python
from pharmatoxai.model_persistence import (
    save_model_package,
    load_model_package,
)

package_path = save_model_package(
    "models/toxicity_model",
    package_path="models/toxicity_model_portable.pkl",
)

loaded = load_model_package(
    package_path,
    load_data=False,
    load_metrics=True,
)

model = loaded["model"]
metadata = loaded["metadata"]
```

The package stores the model components plus the saved files using relative paths, so it can be moved between machines more safely than a directory whose metadata contains machine-specific paths. For a new experiment, prefer `save_model(..., portable_package=True, package_path="experiment.pkl", train_df=train_df, test_df=test_df, cv_results=cv_results, metrics=metrics)` (with the fitted model and X/y arguments). This stores the original X/y and optional full train/test tables with their dtypes and indexes, not just the CSV representations. `metadata["featureSchema"]` records the ordered external pipeline inputs, the final estimator inputs, removed columns and each fitted preprocessing stage. `input_features_required_by_pipeline` is the input to `predict`; never pass just the post-RFE columns to a pipeline. If a mapping cannot be verified, selected or removed features are null. Load with `load_model_package(path, load_data=True, load_cv_results=True, load_ad_info=True)`. Source identifiers, SMILES and other columns are included when full train/test tables are supplied. A portable pickle is executable: only load trusted packages in compatible Python/library environments.

To restore the original saved files as a directory:

```python
loaded = load_model_package(
    "models/toxicity_model_portable.pkl",
    extract_to="restored/toxicity_model",
)
```

### save_pipeline()

Save a preprocessing or modeling pipeline.

**Parameters:**
- `pipeline` (Any): sklearn Pipeline or similar object
- `output_path` (str): Directory where pipeline will be saved
- `pipeline_name` (str, optional): Name for saved pipeline
- `metadata` (Dict[str, Any], optional): Additional metadata

**Returns:**
- `str`: Path to saved pipeline file

**Example:**
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor())
])
pipeline.fit(X_train, y_train)

path = save_pipeline(
    pipeline,
    output_path='pipelines',
    pipeline_name='complete_pipeline',
    metadata={'version': '1.0'}
)
```

### load_pipeline()

Load a saved pipeline.

**Parameters:**
- `pipeline_path` (str): Path to saved pipeline file (.pkl)
- `verbose` (bool): Print loading information (default: True)

**Returns:**
- Pipeline object

**Example:**
```python
pipeline = load_pipeline('pipelines/complete_pipeline.pkl')
predictions = pipeline.predict(X_new)
```

### list_saved_models()

List all saved models in a directory.

**Parameters:**
- `directory` (str): Directory to search
- `task_type` (str, optional): Filter by 'regression' or 'classification'

**Returns:**
- `pd.DataFrame`: Information about saved models

**Example:**
```python
# List all models
models_df = list_saved_models('models')
print(models_df)

# Filter by task type
regression_models = list_saved_models('models', task_type='regression')
```

### export_model_summary()

Export a human-readable summary of a saved model.

**Parameters:**
- `model_path` (str): Path to saved model directory
- `output_file` (str, optional): Save to file (if None, prints to console)

**Returns:**
- `str`: Summary text

**Example:**
```python
# Print to console
summary = export_model_summary('models/toxicity_xgb_v1')

# Save to file
export_model_summary('models/toxicity_xgb_v1', 'model_summary.txt')
```

### delete_model()

Delete a saved model directory.

**Parameters:**
- `model_path` (str): Path to model directory
- `confirm` (bool): Ask for confirmation (default: True)

**Returns:**
- `bool`: True if deletion successful

**Example:**
```python
delete_model('models/old_model')
```

## What Gets Saved?

When you save a model, the following artifacts are stored:

### Required Files
- `model.pkl`: The trained model (joblib format)
- `X_train.csv`: Training features
- `X_test.csv`: Test features
- `y_train.csv`: Training target
- `y_test.csv`: Test target
- `metadata.json`: Comprehensive metadata

### Optional Files (if provided)
- `scaler.pkl`: Preprocessing scaler
- `cv_results.pkl`: Cross-validation results
- `ad_flags.csv`: Applicability domain flags
- `ad_thresholds.pkl`: AD thresholds

### Metadata Contents
The metadata.json file includes:
- Model name and type
- Task type (regression/classification)
- Number of features and samples
- Feature names
- Timestamp
- Library versions (sklearn, numpy, pandas)
- Model parameters
- User-provided metadata

## Advanced Usage

### Saving with Cross-Validation Results

```python
from pharmatoxai import train_regression_model, save_model
from pharmatoxai.training import cross_validate_model

# Train and evaluate
model = train_regression_model(X_train, y_train)
cv_results = cross_validate_model(model, X_train, y_train, cv=5)

# Save with CV results
save_model(
    model, X_train, X_test, y_train, y_test,
    output_path='models',
    model_name='validated_model',
    cv_results=cv_results
)

# Load and access CV results
loaded = load_model('models/validated_model', load_cv_results=True)
print(loaded['cv_results'])
```

### Saving with Applicability Domain

```python
from pharmatoxai import save_model
from pharmatoxai.evaluation import applicability_domain

# Compute applicability domain
ad_flags, ad_thresholds, artifacts = applicability_domain(
    X_train, X_test, alpha=0.975
)

# Save with AD information
save_model(
    model, X_train, X_test, y_train, y_test,
    output_path='models',
    model_name='model_with_ad',
    ad_flags=ad_flags,
    ad_thresholds=ad_thresholds
)

# Load and access AD info
loaded = load_model('models/model_with_ad', load_ad_info=True)
ad_flags = loaded['ad_flags']
ad_thresholds = loaded['ad_thresholds']
```

### Model Management Workflow

```python
from pharmatoxai import list_saved_models, export_model_summary, delete_model

# List all saved models
models_df = list_saved_models('models')
print(f"Found {len(models_df)} models")
print(models_df[['model_name', 'task_type', 'timestamp']])

# Export summaries for documentation
for model_name in models_df['model_name']:
    export_model_summary(
        f'models/{model_name}',
        f'docs/{model_name}_summary.txt'
    )

# Delete old models
old_models = models_df[models_df['timestamp'] < '2024-01-01']
for path in old_models['path']:
    delete_model(path, confirm=False)
```

### Deployment Workflow

```python
# Development: Train and save
model = train_regression_model(X_train, y_train, model_type='xgboost')
save_model(model, X_train, X_test, y_train, y_test, 
           output_path='models', model_name='production_v1')

# Production: Load and predict
loaded = load_model('models/production_v1', load_data=False)
model = loaded['model']

# Make predictions on new data
new_predictions = model.predict(X_new)
```

## Best Practices

1. **Use Descriptive Names**: Give models meaningful names that include version, endpoint, and model type
   ```python
   model_name = 'LD50_xgboost_morganfp_v1'
   ```

2. **Store Metadata**: Include important information in metadata
   ```python
   metadata = {
       'endpoint': 'LD50',
       'units': 'mg/kg',
       'descriptor': 'Morgan FP (r=2, nbits=2048)',
       'preprocessing': 'StandardScaler',
       'notes': 'Trained on ChEMBL dataset'
   }
   ```

3. **Version Your Models**: Use timestamps or version numbers in model names
   ```python
   from datetime import datetime
   timestamp = datetime.now().strftime("%Y%m%d")
   model_name = f'toxicity_model_{timestamp}_v1'
   ```

4. **Document Everything**: Export model summaries for documentation
   ```python
   export_model_summary('models/my_model', 'docs/model_summary.txt')
   ```

5. **Clean Up Old Models**: Regularly review and delete outdated models
   ```python
   models_df = list_saved_models('models')
   # Review and delete as needed
   ```

## Integration with PharmaToxAI Workflows

### Complete QSAR Workflow

```python
from pharmatoxai import (
    load_data,
    stdsmi,
    generate_fingerprints_dataframe,
    clean_descriptors,
    scaffold_split,
    train_regression_model,
    evaluate_model,
    applicability_domain,
    save_model
)

# 1. Load and preprocess
df = load_data('data/compounds.csv')
df = stdsmi(df, smiles_col='SMILES')

# 2. Generate descriptors
df_feat = generate_fingerprints_dataframe(df, 'SMILES_clean')
X = df_feat.filter(like='MorganFP')
y = df['Activity']

# 3. Clean and split
X_clean = clean_descriptors(X)
train_idx, test_idx, _, _ = scaffold_split(df, smiles_col='SMILES_clean')
X_train, X_test = X_clean.iloc[train_idx], X_clean.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# 4. Train
model = train_regression_model(X_train, y_train, model_type='xgboost')

# 5. Evaluate
metrics = evaluate_model(model, X_test, y_test)
print(metrics)

# 6. Applicability domain
ad_flags, ad_thresholds, _ = applicability_domain(X_train, X_test)

# 7. Save everything
save_model(
    model, X_train, X_test, y_train, y_test,
    output_path='models',
    model_name='qsar_activity_xgb',
    ad_flags=ad_flags,
    ad_thresholds=ad_thresholds,
    metadata={
        'endpoint': 'Activity',
        'n_train': len(X_train),
        'n_test': len(X_test),
        'metrics': metrics
    }
)
```

## Troubleshooting

### Common Issues

**Issue: Model file not found**
```python
# Make sure the path is correct
import os
print(os.path.exists('models/my_model'))  # Should be True
```

**Issue: Version mismatch warning**
```python
# Check the sklearn version used to save the model
loaded = load_model('models/my_model')
print(loaded['metadata']['sklearn_version'])
```

**Issue: Large model files**
```python
# Use compression
save_model(..., compress=True)
```

## See Also

- [Training Module](training.md) - Model training functions
- [Evaluation Module](evaluation.md) - Model evaluation metrics
- [Examples](../examples/) - Complete usage examples
