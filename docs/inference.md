# Inference Module

## Overview

The `inference` module provides functions for making predictions with trained QSAR/QSPR models. It handles model loading, feature validation, batch predictions, and uncertainty estimation. Supports both regression and classification models with automatic feature alignment and validation.

## Theory

**Model Deployment and Inference:**

After training a QSAR model, the next critical step is deploying it to make predictions on new molecules. Reliable inference requires:

1. **Feature Consistency**: New data must have identical features in the same order as training data
2. **Model Persistence**: Models must be saved with all preprocessing artifacts and metadata
3. **Validation**: Input data must be validated before prediction to prevent silent failures
4. **Uncertainty Quantification**: For critical decisions, prediction uncertainty should be estimated

**Applicability Domain in Inference:**

Not all predictions are equally reliable. Molecules outside the model's applicability domain (AD) may receive unreliable predictions. During inference:
- Check if new molecules fall within the training space
- Flag extrapolative predictions for manual review
- Use uncertainty estimates as confidence indicators

**Ensemble Predictions:**

Multiple models can be combined for more robust predictions:
- **Averaging**: Reduces variance, improves stability
- **Voting**: Combines diverse model predictions (for classification)
- **Uncertainty**: Model disagreement indicates prediction uncertainty

**Batch Processing:**

For large datasets:
- Process data in manageable chunks to control memory usage
- Track predictions per batch for error handling
- Aggregate results efficiently

## Main Functions

### `predict()`

Make predictions using a saved model on new data.

**Parameters:**
- `model_path` (str): Path to the saved model directory
- `X_new` (pd.DataFrame): Feature matrix for prediction
- `return_proba` (bool): If True and model is classifier, return class probabilities. Default: False
- `verbose` (bool): If True, print prediction information. Default: True

**Returns:**
- If `return_proba=False`: np.ndarray of predictions
- If `return_proba=True` (classification): Tuple of (predictions, probabilities)

**Raises:**
- `ValueError`: If feature names don't match the trained model
- `FileNotFoundError`: If model files are not found

**Example:**
```python
from pharmatoxai.inference import predict

# Regression prediction
predictions = predict('models/my_qsar_model', X_new)
print(f"Predicted pIC50: {predictions[:5]}")

# Classification with probabilities
y_pred, y_proba = predict(
    'models/toxicity_classifier',
    X_new,
    return_proba=True
)
print(f"Predictions: {y_pred[:5]}")
print(f"Class probabilities: {y_proba[:5]}")
```

### `batch_predict()`

Make predictions on multiple batches of data using a saved model.

Useful for processing large datasets in chunks or when data comes from multiple sources that need separate tracking.

**Parameters:**
- `model_path` (str): Path to the saved model directory
- `X_list` (List[pd.DataFrame]): List of feature DataFrames to predict on
- `aggregate` (str): How to combine results - 'concat' (single array) or 'separate' (list). Default: 'concat'
- `verbose` (bool): If True, print progress information. Default: True

**Returns:**
- If `aggregate='concat'`: Single np.ndarray with all predictions concatenated
- If `aggregate='separate'`: List of prediction arrays, one per input DataFrame

**Example:**
```python
from pharmatoxai.inference import batch_predict

# Process multiple data batches
batches = [batch1_df, batch2_df, batch3_df]
all_predictions = batch_predict('models/my_model', batches)
print(f"Total predictions: {len(all_predictions)}")

# Keep predictions separate per batch
predictions_list = batch_predict(
    'models/my_model',
    batches,
    aggregate='separate'
)
for i, preds in enumerate(predictions_list):
    print(f"Batch {i}: {len(preds)} predictions")
```

### `load_and_predict()`

Convenience function to load model and predict, optionally loading data from file.

This high-level function handles common inference workflows including data loading, prediction, and optional metric calculation.

**Parameters:**
- `model_path` (str): Path to the saved model directory
- `data_path` (str, optional): Path to CSV file with data (optional if X_new provided)
- `X_new` (pd.DataFrame, optional): Feature DataFrame for prediction (optional if data_path provided)
- `smiles_col` (str, optional): Column name with SMILES strings
- `target_col` (str, optional): Column name with true labels for metric calculation
- `return_proba` (bool): If True and classifier, return class probabilities. Default: False
- `return_metrics` (bool): If True and target_col provided, calculate metrics. Default: False
- `verbose` (bool): If True, print progress information. Default: True

**Returns:**
- Dictionary containing:
  - `'predictions'`: Array of predictions
  - `'probabilities'`: Class probabilities (if applicable)
  - `'metrics'`: Performance metrics (if requested)
  - `'data'`: Original data DataFrame
  - `'model_info'`: Metadata about the loaded model

**Example:**
```python
from pharmatoxai.inference import load_and_predict

# Predict from CSV file
result = load_and_predict(
    model_path='models/my_model',
    data_path='new_compounds.csv'
)
predictions = result['predictions']

# Predict and evaluate
result = load_and_predict(
    model_path='models/toxicity_model',
    data_path='test_set.csv',
    target_col='toxicity',
    return_proba=True,
    return_metrics=True
)
print(f"Accuracy: {result['metrics']['accuracy']:.4f}")
```

### `predict_with_uncertainty()`

Make predictions with uncertainty estimation using ensemble models or model ensembles.

**Parameters:**
- `model_path` (str): Path to the saved model directory
- `X_new` (pd.DataFrame): Feature matrix for prediction
- `n_estimators` (int, optional): Number of base estimators to use for uncertainty (for ensemble models)
- `return_std` (bool): If True, return standard deviation of predictions. Default: True
- `verbose` (bool): If True, print information. Default: True

**Returns:**
- Tuple of (predictions, uncertainty) where uncertainty is the standard deviation across predictions

**Example:**
```python
from pharmatoxai.inference import predict_with_uncertainty

# Get predictions with uncertainty
predictions, std = predict_with_uncertainty(
    'models/my_model',
    X_new,
    return_std=True
)

# Flag high-uncertainty predictions
high_uncertainty = std > std.mean() + 2*std.std()
print(f"High uncertainty predictions: {high_uncertainty.sum()}")
```

### `get_model_info()`

Get information about a saved model without loading it.

**Parameters:**
- `model_path` (str): Path to the saved model directory
- `verbose` (bool): If True, print model information. Default: True

**Returns:**
- Dictionary with model metadata (name, type, features, etc.)

**Example:**
```python
from pharmatoxai.inference import get_model_info

info = get_model_info('models/my_model')
print(f"Model: {info['model_name']}")
print(f"Task: {info['task_type']}")
print(f"Features: {info['n_features']}")
print(f"Training samples: {info['n_train_samples']}")
```

### `validate_features()`

Validate that input features match the expected features from a trained model.

**Parameters:**
- `model_path` (str): Path to the saved model directory
- `X_new` (pd.DataFrame): Feature matrix to validate
- `raise_error` (bool): If True, raise error on validation failure. Default: True
- `verbose` (bool): If True, print validation information. Default: True

**Returns:**
- Dictionary with validation results:
  - `'valid'`: Boolean indicating if features are valid
  - `'missing_features'`: List of missing features
  - `'extra_features'`: List of extra features
  - `'n_expected'`: Number of expected features
  - `'n_provided'`: Number of provided features

**Example:**
```python
from pharmatoxai.inference import validate_features

# Validate features before prediction
validation = validate_features('models/my_model', X_new)

if validation['valid']:
    print("Features are valid!")
else:
    print(f"Missing: {validation['missing_features']}")
    print(f"Extra: {validation['extra_features']}")
```

## Common Use Cases

### Basic Prediction Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.inference import predict

# 1. Load new molecules
df_new = load_data('new_molecules.csv')

# 2. Standardize SMILES
df_new = standard_smiles(df_new, smiles_col='SMILES')

# 3. Generate features (must match training!)
df_feat = generate_fingerprints_dataframe(
    df_new,
    smiles_col='SMILES_clean',
    radius=2,
    n_bits=2048,
    fp_type='morgan'
)

# 4. Predict
X_new = df_feat.filter(like='MorganFP_')
predictions = predict('models/my_qsar_model', X_new)

# 5. Add predictions to dataframe
df_new['predicted_activity'] = predictions
```

### Prediction with Validation

```python
from pharmatoxai.inference import validate_features, predict

# Validate features first
validation = validate_features('models/my_model', X_new, raise_error=False)

if not validation['valid']:
    print(f"Warning: {len(validation['missing_features'])} missing features")
    print(f"First few missing: {validation['missing_features'][:5]}")
    # Handle validation failure
else:
    # Proceed with prediction
    predictions = predict('models/my_model', X_new)
```

### Batch Processing Large Datasets

```python
from pharmatoxai.inference import batch_predict
import numpy as np

# Split large dataset into batches
batch_size = 1000
n_batches = int(np.ceil(len(X_large) / batch_size))

batches = [
    X_large.iloc[i*batch_size:(i+1)*batch_size]
    for i in range(n_batches)
]

# Process all batches
all_predictions = batch_predict(
    'models/my_model',
    batches,
    aggregate='concat',
    verbose=True
)

print(f"Processed {len(all_predictions)} molecules")
```

### Classification with Probability Thresholding

```python
from pharmatoxai.inference import predict

# Get predictions and probabilities
y_pred, y_proba = predict(
    'models/toxicity_classifier',
    X_new,
    return_proba=True
)

# Apply custom probability threshold
threshold = 0.7
confident_predictions = y_proba[:, 1] >= threshold

print(f"Confident predictions: {confident_predictions.sum()}/{len(y_pred)}")
print(f"Uncertain predictions need review: {(~confident_predictions).sum()}")

# Flag uncertain predictions
df_new['prediction'] = y_pred
df_new['confidence'] = y_proba[:, 1]
df_new['needs_review'] = ~confident_predictions
```

### Uncertainty-Based Prediction Ranking

```python
from pharmatoxai.inference import predict_with_uncertainty

# Get predictions with uncertainty
predictions, uncertainty = predict_with_uncertainty(
    'models/my_model',
    X_new
)

# Rank by certainty (low uncertainty = high confidence)
df_new['prediction'] = predictions
df_new['uncertainty'] = uncertainty
df_new = df_new.sort_values('uncertainty')

# Top confident predictions
print("Most confident predictions:")
print(df_new.head(10)[['SMILES', 'prediction', 'uncertainty']])

# Flag high-uncertainty predictions for review
high_uncertainty_threshold = uncertainty.quantile(0.9)
df_new['flag_for_review'] = df_new['uncertainty'] > high_uncertainty_threshold
```

### Ensemble Model Predictions

```python
from pharmatoxai.inference import load_ensemble_models, predict_ensemble

# Load multiple models
models = load_ensemble_models([
    'models/xgboost_model',
    'models/rf_model',
    'models/lgbm_model'
])

# Predict with ensemble
predictions, individual_preds = predict_ensemble(
    models,
    X_new,
    return_individual=True
)

# Analyze model agreement
model_std = individual_preds.std(axis=1)
df_new['ensemble_prediction'] = predictions
df_new['model_agreement'] = 1 - (model_std / predictions.std())

print(f"Average model agreement: {df_new['model_agreement'].mean():.3f}")
```

### Production Deployment Example

```python
from pharmatoxai.inference import predict, validate_features
import logging

def production_predict(model_path, X_new):
    """Production-ready prediction with error handling."""
    
    logger = logging.getLogger(__name__)
    
    try:
        # Validate features
        validation = validate_features(model_path, X_new, raise_error=False)
        
        if not validation['valid']:
            logger.error(f"Feature validation failed: {validation}")
            return None
        
        # Make predictions
        predictions = predict(model_path, X_new, verbose=False)
        
        logger.info(f"Successfully predicted {len(predictions)} samples")
        return predictions
        
    except FileNotFoundError as e:
        logger.error(f"Model not found: {e}")
        return None
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return None

# Usage
predictions = production_predict('models/production_v1', X_new)
if predictions is not None:
    print(f"Predictions: {predictions}")
```

## Ensemble Methods

### Loading Ensemble Models

```python
from pharmatoxai.inference import load_ensemble_models

# Load multiple models for ensemble
model_paths = [
    'models/xgboost_fold1',
    'models/xgboost_fold2',
    'models/xgboost_fold3',
    'models/xgboost_fold4',
    'models/xgboost_fold5'
]

models = load_ensemble_models(model_paths)
print(f"Loaded {len(models)} models for ensemble")
```

### Ensemble Regression Predictions

```python
from pharmatoxai.inference import predict_ensemble

# Average predictions from multiple models
predictions_mean, predictions_all = predict_ensemble(
    models,
    X_new,
    method='mean',
    return_individual=True
)

# Calculate prediction interval
predictions_std = predictions_all.std(axis=1)
lower_bound = predictions_mean - 1.96 * predictions_std
upper_bound = predictions_mean + 1.96 * predictions_std

df_new['prediction'] = predictions_mean
df_new['lower_95'] = lower_bound
df_new['upper_95'] = upper_bound
```

### Ensemble Classification Predictions

```python
from pharmatoxai.inference import predict_ensemble_classification

# Voting ensemble for classification
y_pred, y_proba = predict_ensemble_classification(
    models,
    X_new,
    voting='soft',
    return_proba=True
)

print(f"Ensemble predictions: {y_pred}")
print(f"Average probabilities: {y_proba}")
```

## Integration with Other Modules

### Complete Prediction Pipeline

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.model_persistence import load_model
from pharmatoxai.inference import predict
from pharmatoxai.evaluation import applicability_domain

# 1. Load and preprocess
df = load_data('new_compounds.csv')
df = standard_smiles(df, smiles_col='SMILES')

# 2. Generate features
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')
X_new = df_feat.filter(like='MorganFP_')

# 3. Load model and training data
loaded = load_model('models/my_qsar_model', load_data=True)
model = loaded['model']
X_train = loaded['X_train']

# 4. Check applicability domain
ad_flags, ad_thresholds, artifacts = applicability_domain(
    X_train, X_new, alpha=0.975
)

# 5. Make predictions
predictions = predict('models/my_qsar_model', X_new)

# 6. Combine results
df['prediction'] = predictions
df['inside_AD'] = ad_flags['inside_AD']
df['reliable'] = df['inside_AD']

print(f"Predictions inside AD: {df['reliable'].sum()}/{len(df)}")
```

## Best Practices

1. **Always Validate Features**: Check that new data has the correct features before prediction
   ```python
   validation = validate_features(model_path, X_new)
   ```

2. **Use Batch Processing for Large Datasets**: Avoid memory issues with large predictions
   ```python
   predictions = batch_predict(model_path, data_batches)
   ```

3. **Check Applicability Domain**: Flag predictions outside training space
   ```python
   ad_flags = applicability_domain(X_train, X_new)
   df['reliable'] = ad_flags['inside_AD']
   ```

4. **Quantify Uncertainty**: Use ensemble methods or uncertainty estimation
   ```python
   predictions, uncertainty = predict_with_uncertainty(model_path, X_new)
   ```

5. **Handle Errors Gracefully**: Use try-except blocks in production
   ```python
   try:
       predictions = predict(model_path, X_new)
   except ValueError as e:
       print(f"Prediction error: {e}")
   ```

6. **Log Predictions**: Keep records of predictions for traceability
   ```python
   import logging
   logger.info(f"Predicted {len(predictions)} samples at {timestamp}")
   ```

7. **Feature Consistency**: Ensure features match training exactly
   ```python
   # Use same fingerprint parameters as training
   df_feat = generate_fingerprints_dataframe(
       df, smiles_col='SMILES_clean',
       radius=2, n_bits=2048, fp_type='morgan'
   )
   ```

8. **Version Control Models**: Track which model version was used
   ```python
   info = get_model_info(model_path)
   df['model_version'] = info['model_name']
   ```

## Error Handling

```python
from pharmatoxai.inference import predict, validate_features

def safe_predict(model_path, X_new):
    """Safe prediction with comprehensive error handling."""
    
    # Check if model exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Validate features
    try:
        validation = validate_features(model_path, X_new, raise_error=False)
        
        if not validation['valid']:
            print(f"Warning: Feature mismatch detected")
            print(f"  Missing: {len(validation['missing_features'])} features")
            print(f"  Extra: {len(validation['extra_features'])} features")
            
            if len(validation['missing_features']) > 0:
                raise ValueError("Cannot predict: missing required features")
    
    except Exception as e:
        print(f"Validation error: {e}")
        raise
    
    # Make predictions
    try:
        predictions = predict(model_path, X_new, verbose=True)
        return predictions
    
    except Exception as e:
        print(f"Prediction error: {e}")
        raise

# Usage
try:
    predictions = safe_predict('models/my_model', X_new)
    print(f"Success: {len(predictions)} predictions")
except Exception as e:
    print(f"Failed: {e}")
```

## See Also

- [Model Persistence](model_persistence.md) - Saving and loading models
- [Evaluation Module](evaluation.md) - Model evaluation and metrics
- [Workflows](workflows.md) - End-to-end workflows
- [Training Module](training.md) - Model training functions
