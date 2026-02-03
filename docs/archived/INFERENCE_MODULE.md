# Inference Module - PharmaToxAI

The inference module provides simple and powerful functions to make predictions with trained QSAR/QSPR models. It supports both single model inference and ensemble inference with uncertainty estimation.

## Quick Start

### Single Model Inference

```python
from pharmatoxai.inference import predict

# Load model and make predictions
predictions = predict('models/my_qsar_model', X_new)
```

### Ensemble Inference

```python
from pharmatoxai.inference import load_ensemble_models, predict_ensemble

# Load multiple models as ensemble
ensemble = load_ensemble_models([
    'models/random_forest_model',
    'models/xgboost_model', 
    'models/ridge_model'
])

# Make predictions with uncertainty
result = predict_ensemble(ensemble, X_new)

# Access predictions and uncertainty
predictions = result['predictions']
uncertainty = result['std']
confidence_interval = (result['lower_bound'], result['upper_bound'])
```

## Core Functions

### Single Model Functions

#### `predict(model_path, X_new, return_proba=False, verbose=True)`
Make predictions with a saved model.

**Parameters:**
- `model_path`: Path to saved model directory
- `X_new`: Feature DataFrame for prediction
- `return_proba`: If True, return class probabilities (classification only)
- `verbose`: Print progress information

**Returns:** 
- Predictions array (or tuple of predictions and probabilities if return_proba=True)

**Example:**
```python
# Regression
predictions = predict('models/pic50_model', X_new)

# Classification with probabilities
y_pred, y_proba = predict('models/toxicity_clf', X_new, return_proba=True)
```

---

#### `batch_predict(model_path, X_list, aggregate='concat', verbose=True)`
Process multiple data batches.

**Parameters:**
- `model_path`: Path to saved model
- `X_list`: List of DataFrames to predict on
- `aggregate`: 'concat' (combine) or 'separate' (keep separate)
- `verbose`: Print progress

**Returns:**
- Combined array (if aggregate='concat') or list of arrays (if aggregate='separate')

**Example:**
```python
batches = [batch1_df, batch2_df, batch3_df]
all_predictions = batch_predict('models/my_model', batches)
```

---

#### `load_and_predict(model_path, data_path=None, X_new=None, target_col=None, return_proba=False, return_metrics=False, verbose=True)`
High-level convenience function combining loading and prediction.

**Parameters:**
- `model_path`: Path to saved model
- `data_path`: Path to CSV file (optional if X_new provided)
- `X_new`: Feature DataFrame (optional if data_path provided)
- `target_col`: True labels column for metrics (optional)
- `return_proba`: Return probabilities for classification
- `return_metrics`: Calculate performance metrics
- `verbose`: Print information

**Returns:**
- Dictionary with predictions, metrics, and metadata

**Example:**
```python
result = load_and_predict(
    model_path='models/my_model',
    data_path='new_compounds.csv',
    target_col='activity',
    return_metrics=True
)
print(f"R²: {result['metrics']['r2']:.4f}")
```

---

#### `predict_with_uncertainty(model_path, X_new, n_estimators=None, verbose=True)`
Get predictions with uncertainty for tree-based ensembles.

**Parameters:**
- `model_path`: Path to saved model (must be tree ensemble)
- `X_new`: Features for prediction
- `n_estimators`: Number of trees to use (None = all)
- `verbose`: Print information

**Returns:**
- Dictionary with predictions, std, lower_bound, upper_bound

**Example:**
```python
result = predict_with_uncertainty('models/rf_model', X_new)
for i in range(len(result['predictions'])):
    pred = result['predictions'][i]
    std = result['std'][i]
    print(f"Sample {i}: {pred:.2f} ± {std:.2f}")
```

---

### Ensemble Functions

#### `load_ensemble_models(model_paths, verbose=True)`
Load multiple models to create an ensemble.

**Parameters:**
- `model_paths`: List of paths to model directories
- `verbose`: Print loading information

**Returns:**
- Ensemble dictionary with models, metadata, and compatibility info

**Validation:**
- Checks that all models have same task type (regression/classification)
- Validates feature compatibility
- Returns detailed metadata for each model

**Example:**
```python
ensemble = load_ensemble_models([
    'models/random_forest',
    'models/xgboost',
    'models/lightgbm'
])
print(f"Loaded {ensemble['n_models']} models")
```

---

#### `predict_ensemble(ensemble, X_new, aggregation='mean', return_individual=False, return_uncertainty=True, confidence_level=0.95, verbose=True)`
Make regression predictions with ensemble and uncertainty estimation.

**Parameters:**
- `ensemble`: Ensemble from load_ensemble_models()
- `X_new`: Features for prediction
- `aggregation`: 'mean', 'median', or 'weighted_mean'
- `return_individual`: Return predictions from each model
- `return_uncertainty`: Calculate uncertainty metrics
- `confidence_level`: Confidence level for intervals (default 0.95)
- `verbose`: Print progress

**Returns:**
- Dictionary with:
  - `predictions`: Aggregated predictions
  - `std`: Standard deviation across models
  - `lower_bound`: Lower confidence interval bound
  - `upper_bound`: Upper confidence interval bound
  - `model_agreement`: Agreement score (0-1, higher = better)
  - `individual_predictions`: Per-model predictions (if requested)

**Example:**
```python
result = predict_ensemble(ensemble, X_new, aggregation='mean')
for i in range(len(result['predictions'])):
    pred = result['predictions'][i]
    std = result['std'][i]
    lower = result['lower_bound'][i]
    upper = result['upper_bound'][i]
    agreement = result['model_agreement'][i]
    
    print(f"Sample {i}:")
    print(f"  Prediction: {pred:.2f} ± {std:.2f}")
    print(f"  95% CI: [{lower:.2f}, {upper:.2f}]")
    print(f"  Agreement: {agreement:.2f}")
```

---

#### `predict_ensemble_classification(ensemble, X_new, return_proba=True, return_individual=False, voting='soft', verbose=True)`
Make classification predictions with ensemble voting.

**Parameters:**
- `ensemble`: Ensemble from load_ensemble_models()
- `X_new`: Features for prediction
- `return_proba`: Return class probabilities
- `return_individual`: Return per-model predictions
- `voting`: 'soft' (probability averaging) or 'hard' (majority vote)
- `verbose`: Print progress

**Returns:**
- Dictionary with:
  - `predictions`: Final class predictions
  - `probabilities`: Aggregated probabilities (soft voting)
  - `prediction_entropy`: Entropy (uncertainty measure)
  - `vote_counts`: Vote counts per class (hard voting)
  - `individual_predictions`: Per-model predictions (if requested)

**Example:**
```python
result = predict_ensemble_classification(ensemble, X_new, voting='soft')
for i in range(len(result['predictions'])):
    pred = result['predictions'][i]
    probs = result['probabilities'][i]
    entropy = result['prediction_entropy'][i]
    
    print(f"Sample {i}: Class {pred}")
    print(f"  Probabilities: {probs}")
    print(f"  Uncertainty (entropy): {entropy:.3f}")
```

---

#### `evaluate_ensemble(ensemble, X_test, y_test, verbose=True)`
Compare ensemble performance against individual models.

**Parameters:**
- `ensemble`: Ensemble from load_ensemble_models()
- `X_test`: Test features
- `y_test`: True test labels
- `verbose`: Print results

**Returns:**
- Dictionary with:
  - `ensemble_metrics`: Metrics for ensemble
  - `individual_metrics`: Metrics for each model
  - `improvement`: Improvement over best individual model

**Example:**
```python
results = evaluate_ensemble(ensemble, X_test, y_test)
print(f"Ensemble R²: {results['ensemble_metrics']['r2']:.4f}")
print(f"Best individual R²: {max(m['r2'] for m in results['individual_metrics'].values()):.4f}")
print(f"Improvement: +{results['improvement']['r2']:.4f}")
```

---

#### `load_and_predict_ensemble(model_paths, data_path=None, X_new=None, target_col=None, aggregation='mean', return_uncertainty=True, return_metrics=False, verbose=True)`
Convenience function for one-step ensemble inference.

**Parameters:**
- `model_paths`: List of model directory paths
- `data_path`: CSV file path (optional if X_new provided)
- `X_new`: Features DataFrame (optional if data_path provided)
- `target_col`: True labels column for metrics
- `aggregation`: Aggregation method
- `return_uncertainty`: Calculate uncertainty
- `return_metrics`: Calculate performance metrics
- `verbose`: Print progress

**Returns:**
- Dictionary with predictions, uncertainty, metrics, and ensemble info

**Example:**
```python
result = load_and_predict_ensemble(
    model_paths=['models/m1', 'models/m2', 'models/m3'],
    data_path='test_data.csv',
    target_col='activity',
    return_metrics=True
)
print(f"Ensemble used {result['ensemble_info']['n_models']} models")
print(f"R²: {result['metrics']['r2']:.4f}")
print(f"Mean uncertainty: {np.mean(result['std']):.4f}")
```

---

### Utility Functions

#### `get_model_info(model_path, verbose=True)`
Get model metadata without loading the model.

#### `validate_features(model_path, X_new, raise_error=False)`
Validate that input features match the trained model.

---

## Uncertainty Metrics Explained

### For Regression Ensembles

**Standard Deviation (`std`)**: 
- Measures disagreement between models
- Higher values indicate more uncertainty
- Useful for identifying problematic predictions

**Confidence Intervals (`lower_bound`, `upper_bound`)**:
- 95% confidence interval by default
- Based on normal approximation
- Wider intervals = more uncertainty

**Model Agreement (`model_agreement`)**:
- Scale 0-1, higher = better agreement
- Calculated as 1 / (1 + coefficient_of_variation)
- Values close to 1 indicate high confidence

### For Classification Ensembles

**Prediction Entropy (`prediction_entropy`)**:
- Measures uncertainty in probability distribution
- Higher entropy = more uncertain
- Range: 0 (certain) to log(n_classes) (maximum uncertainty)

**Vote Agreement (`vote_agreement`)**:
- For hard voting: fraction of models agreeing
- Range: 0-1, higher = stronger consensus

---

## Complete Examples

See the `examples/` directory for complete working examples:

- `example_inference.py` - Single model inference examples
- `example_ensemble_inference.py` - Ensemble inference examples

Run examples:
```bash
python examples/example_inference.py
python examples/example_ensemble_inference.py
```

---

## Best Practices

1. **Feature Validation**: Always validate features before prediction
   ```python
   validation = validate_features(model_path, X_new)
   if not validation['valid']:
       print(f"Warning: {validation['message']}")
   ```

2. **Ensemble Size**: Use 3-7 diverse models for best results
   - More models = more computation but better uncertainty estimates
   - Different algorithms provide complementary predictions

3. **Aggregation Methods**:
   - `mean`: Default, works well for most cases
   - `median`: More robust to outlier predictions
   - `weighted_mean`: Gives more weight to more consistent models

4. **Uncertainty Interpretation**:
   - High uncertainty → model is unsure, predictions less reliable
   - Low uncertainty → model is confident, predictions more trustworthy
   - Use uncertainty to flag compounds needing expert review

5. **Task-Specific Considerations**:
   - **Regression**: Use `predict_ensemble()` with uncertainty metrics
   - **Classification**: Use soft voting for probability calibration

---

## Error Handling

The inference module performs comprehensive validation:

- **Feature Mismatch**: Raises informative errors about missing features
- **Model Compatibility**: Validates ensemble models have same task type
- **File Not Found**: Clear messages about missing model files
- **Incompatible Models**: Prevents mixing regression/classification models

---

## Performance Tips

1. **Batch Processing**: Use `batch_predict()` for large datasets
2. **Feature Ordering**: Models automatically reorder features to match training
3. **Memory Usage**: Load ensemble models once, reuse for multiple predictions
4. **Parallel Processing**: Ensemble predictions are independent (future: parallelize)

---

## Citation

If you use this inference module in your research, please cite PharmaToxAI:

```
PharmaToxAI: A modular QSAR/QSPR framework for drug discovery
https://github.com/juanjosecas/PharmaToxAI
```
