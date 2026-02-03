# Workflows Module

## Overview

The `workflows` module provides high-level, integrated functions for rapid QSAR/QSPR model development. It combines multiple steps (curation, featurization, splitting, training, evaluation) into single-function workflows for quick prototyping and exploratory analysis of new datasets.

## Theory

**Rapid Prototyping in QSAR:**

When exploring a new dataset or endpoint, researchers need to quickly assess:
- Is the data quality sufficient?
- Which model type performs best?
- Are the predictions reliable?
- What is the achievable performance?

Integrated workflows automate the repetitive steps to accelerate this exploration phase.

**End-to-End Workflows:**

A complete QSAR workflow includes:
1. **Data Loading**: Import molecular structures and activities
2. **Curation**: Standardize SMILES and filter invalid structures
3. **Featurization**: Generate molecular descriptors or fingerprints
4. **Splitting**: Create train/test sets (stratified or scaffold-based)
5. **Training**: Build predictive model with hyperparameter tuning
6. **Evaluation**: Assess performance with metrics and plots
7. **Reporting**: Document results for reproducibility

Workflows reduce this multi-step process to a single function call.

**When to Use Workflows:**

**Use workflows for:**
- Initial dataset exploration
- Quick model prototyping
- Comparing different approaches rapidly
- Teaching and demonstrations
- Generating baseline results

**Use individual modules for:**
- Production pipelines requiring fine control
- Custom preprocessing or feature engineering
- Advanced model architectures
- Detailed hyperparameter optimization
- Publication-quality analyses

**Workflow Design Philosophy:**

PharmaToxAI workflows follow these principles:
- **Sensible defaults**: Works out-of-the-box for most datasets
- **Explicit parameters**: No hidden magic or automatic decisions
- **Complete output**: Return model, data, metrics, and plots
- **Reproducibility**: Accept random_state for deterministic results
- **Flexibility**: Support common variations via parameters

## Main Functions

### `quick_qsar_workflow()`

Rapid end-to-end QSAR workflow from raw data to trained model.

This function automates the complete QSAR modeling pipeline for quick assessment of new datasets. It performs: SMILES standardization → Fingerprint generation → Train/test split → Model training → Evaluation.

**Parameters:**
- `df` (pd.DataFrame): DataFrame with SMILES and target columns
- `smiles_col` (str): Name of SMILES column. Default: `'SMILES'`
- `target_col` (str): Name of target column (continuous for regression). Default: `'Activity'`
- `model_type` (str): Model type to train. Options: `'xgboost'`, `'random_forest'`, `'lasso'`, `'svr'`, `'lgbm'`. Default: `'xgboost'`
- `test_size` (float): Fraction of data for test set (0.0-1.0). Default: `0.2`
- `fingerprint_type` (str): Type of fingerprint. Options: `'morgan'`, `'rdkit'`, `'maccs'`. Default: `'morgan'`
- `fp_radius` (int): Radius for Morgan fingerprints. Default: `2`
- `fp_n_bits` (int): Number of bits for fingerprints. Default: `2048`
- `tune` (bool): If True, perform GridSearchCV hyperparameter tuning. Default: `True`
- `transform_target` (bool): If True, apply target transformation. Default: `True`
- `transform_method` (str, optional): Target transformation method (None for auto-selection)
- `split_method` (str): Data splitting method. Options: `'stratified'`, `'scaffold'`. Default: `'stratified'`
- `show_plots` (bool): If True, display evaluation plots. Default: `True`
- `save_report` (str, optional): If provided, save report to this path (text format)
- `random_state` (int): Random seed for reproducibility. Default: `42`
- `verbose` (bool): If True, print progress information. Default: `True`

**Returns:**
- Dictionary containing:
  - `'model'`: Trained model
  - `'metrics'`: Dict with R², RMSE, MAE, MAPE, max_error
  - `'data'`: Dict with X_train, y_train, X_test, y_test, feature names
  - `'predictions'`: Dict with y_pred and residuals
  - `'report_path'`: Path to saved report (if save_report provided)

**Example:**
```python
from pharmatoxai.data_io import load_data
from pharmatoxai.workflows import quick_qsar_workflow

# Load your data
df = load_data('my_dataset.csv')

# Run complete workflow
results = quick_qsar_workflow(
    df,
    smiles_col='SMILES',
    target_col='pIC50',
    model_type='xgboost',
    fingerprint_type='morgan',
    split_method='scaffold',
    show_plots=True,
    random_state=42
)

# Access results
print(f"R² = {results['metrics']['r2']:.3f}")
print(f"RMSE = {results['metrics']['rmse']:.3f}")
model = results['model']
```

### `compare_models_visual()`

Visual comparison of multiple trained models.

Creates comparison plots and metrics table for model selection. Useful for evaluating different model types or hyperparameter configurations.

**Parameters:**
- `models_dict` (Dict[str, Any]): Dictionary with model names as keys and trained models as values
- `X_test` (pd.DataFrame): Test features
- `y_test` (pd.Series): Test targets
- `metrics` (List[str], optional): List of metrics to compare. Default: `['r2', 'rmse', 'mae']`
- `show_plot` (bool): If True, display comparison plots. Default: `True`

**Returns:**
- pd.DataFrame with comparison metrics (sorted by R²)

**Example:**
```python
from pharmatoxai.workflows import compare_models_visual
from pharmatoxai.training import train_qsar_model

# Train multiple models
xgb_model = train_qsar_model(X_train, y_train, model_type='xgboost')
rf_model = train_qsar_model(X_train, y_train, model_type='random_forest')
lasso_model = train_qsar_model(X_train, y_train, model_type='lasso')

# Compare models
models = {
    'XGBoost': xgb_model,
    'Random Forest': rf_model,
    'Lasso': lasso_model
}

comparison = compare_models_visual(models, X_test, y_test, show_plot=True)
print(comparison)

# Best model
best_model_name = comparison.index[0]
print(f"Best model: {best_model_name}")
```

## Common Use Cases

### Quick Dataset Exploration

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.workflows import quick_qsar_workflow

# Load data
df = load_data('new_endpoint.csv')
print(f"Dataset: {len(df)} compounds")

# Quick exploration with default settings
results = quick_qsar_workflow(
    df,
    smiles_col='SMILES',
    target_col='Activity',
    show_plots=True
)

print("\nResults Summary:")
print(f"  R² = {results['metrics']['r2']:.3f}")
print(f"  RMSE = {results['metrics']['rmse']:.3f}")
print(f"  MAE = {results['metrics']['mae']:.3f}")

# Assess if dataset is worth deeper investigation
if results['metrics']['r2'] > 0.6:
    print("✅ Dataset shows promise - proceed with detailed analysis")
else:
    print("⚠️ Poor performance - check data quality or try different approaches")
```

### Comparing Fingerprint Types

```python
from pharmatoxai.workflows import quick_qsar_workflow

# Test different fingerprints
fingerprint_types = ['morgan', 'rdkit', 'maccs']
results_dict = {}

for fp_type in fingerprint_types:
    print(f"\n{'='*60}")
    print(f"Testing {fp_type.upper()} fingerprints")
    print('='*60)
    
    results = quick_qsar_workflow(
        df,
        smiles_col='SMILES',
        target_col='pIC50',
        fingerprint_type=fp_type,
        model_type='xgboost',
        show_plots=False,
        verbose=False
    )
    
    results_dict[fp_type] = results['metrics']
    print(f"{fp_type}: R² = {results['metrics']['r2']:.3f}")

# Find best fingerprint
best_fp = max(results_dict, key=lambda x: results_dict[x]['r2'])
print(f"\nBest fingerprint: {best_fp} (R² = {results_dict[best_fp]['r2']:.3f})")
```

### Comparing Split Methods

```python
from pharmatoxai.workflows import quick_qsar_workflow

# Compare stratified vs scaffold splitting
print("STRATIFIED SPLIT (random, easier)")
results_strat = quick_qsar_workflow(
    df,
    split_method='stratified',
    show_plots=False
)

print("\nSCAFFOLD SPLIT (by structure, harder)")
results_scaffold = quick_qsar_workflow(
    df,
    split_method='scaffold',
    show_plots=False
)

print("\nComparison:")
print(f"  Stratified R² = {results_strat['metrics']['r2']:.3f}")
print(f"  Scaffold R²   = {results_scaffold['metrics']['r2']:.3f}")
print(f"  Gap          = {results_strat['metrics']['r2'] - results_scaffold['metrics']['r2']:.3f}")

if results_strat['metrics']['r2'] - results_scaffold['metrics']['r2'] > 0.15:
    print("⚠️ Large performance gap - model may be overfitting to scaffolds")
```

### Model Selection Workflow

```python
from pharmatoxai.training import train_qsar_model
from pharmatoxai.workflows import compare_models_visual

# Train multiple model types
model_types = ['xgboost', 'random_forest', 'lasso', 'lgbm']
models = {}

for model_type in model_types:
    print(f"Training {model_type}...")
    model = train_qsar_model(
        X_train, y_train,
        model_type=model_type,
        tune=True,
        verbose=False
    )
    models[model_type] = model

# Visual comparison
comparison = compare_models_visual(
    models,
    X_test, y_test,
    show_plot=True
)

print("\nModel Performance:")
print(comparison)

# Select best model
best_model = comparison.index[0]
best_r2 = comparison.loc[best_model, 'r2']

print(f"\nBest model: {best_model} (R² = {best_r2:.3f})")
```

### Complete Publication-Ready Workflow

```python
from pharmatoxai.data_io import load_data, save_data
from pharmatoxai.workflows import quick_qsar_workflow
from pharmatoxai.model_persistence import save_model
from pharmatoxai.evaluation import applicability_domain

# 1. Load and run workflow
df = load_data('compounds.csv')

results = quick_qsar_workflow(
    df,
    smiles_col='SMILES',
    target_col='LogS',
    model_type='xgboost',
    fingerprint_type='morgan',
    fp_radius=2,
    fp_n_bits=2048,
    split_method='scaffold',
    tune=True,
    show_plots=True,
    save_report='reports/model_report.txt',
    random_state=42
)

# 2. Check applicability domain
X_train = results['data']['X_train']
X_test = results['data']['X_test']

ad_flags, ad_thresholds, ad_artifacts = applicability_domain(
    X_train, X_test, alpha=0.975
)

print(f"\nApplicability Domain:")
print(f"  Inside AD: {ad_flags['inside_AD'].sum()}/{len(ad_flags)}")

# 3. Save model with all artifacts
model = results['model']
y_train = results['data']['y_train']
y_test = results['data']['y_test']

save_model(
    model, X_train, X_test, y_train, y_test,
    output_path='models',
    model_name='LogS_XGBoost_Scaffold',
    ad_flags=ad_flags,
    ad_thresholds=ad_thresholds,
    metadata={
        'endpoint': 'LogS (water solubility)',
        'fingerprint': 'Morgan (r=2, n_bits=2048)',
        'split': 'Scaffold split',
        'metrics': results['metrics']
    }
)

# 4. Save predictions
test_df = results['data']['test_df'].copy()
test_df['prediction'] = results['predictions']['y_pred']
test_df['residual'] = results['predictions']['residuals']
test_df['inside_AD'] = ad_flags['inside_AD'].values
save_data(test_df, 'results/test_predictions.csv')

print("\n✅ Complete workflow finished!")
print(f"  Model saved: models/LogS_XGBoost_Scaffold")
print(f"  Report saved: reports/model_report.txt")
print(f"  Predictions saved: results/test_predictions.csv")
```

### Batch Processing Multiple Endpoints

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.workflows import quick_qsar_workflow
import pandas as pd

# Load data with multiple endpoints
df = load_data('multi_endpoint_data.csv')

endpoints = ['LogS', 'LogP', 'pKa', 'Permeability']
results_summary = []

for endpoint in endpoints:
    print(f"\n{'='*70}")
    print(f"Processing endpoint: {endpoint}")
    print('='*70)
    
    # Skip if column missing
    if endpoint not in df.columns:
        print(f"  Skipping (column not found)")
        continue
    
    # Remove missing values for this endpoint
    df_clean = df.dropna(subset=[endpoint])
    print(f"  Samples: {len(df_clean)}")
    
    # Run workflow
    results = quick_qsar_workflow(
        df_clean,
        smiles_col='SMILES',
        target_col=endpoint,
        model_type='xgboost',
        show_plots=False,
        verbose=False,
        random_state=42
    )
    
    # Collect results
    results_summary.append({
        'endpoint': endpoint,
        'n_samples': len(df_clean),
        'r2': results['metrics']['r2'],
        'rmse': results['metrics']['rmse'],
        'mae': results['metrics']['mae']
    })
    
    print(f"  R² = {results['metrics']['r2']:.3f}")

# Summary table
summary_df = pd.DataFrame(results_summary)
summary_df = summary_df.sort_values('r2', ascending=False)
print("\n" + "="*70)
print("SUMMARY OF ALL ENDPOINTS")
print("="*70)
print(summary_df.to_string(index=False))
```

### Rapid Prototyping with Different Configurations

```python
from pharmatoxai.workflows import quick_qsar_workflow
from itertools import product
import pandas as pd

# Define parameter grid
param_grid = {
    'model_type': ['xgboost', 'random_forest'],
    'fingerprint_type': ['morgan', 'rdkit'],
    'split_method': ['stratified', 'scaffold']
}

# Test all combinations
results_list = []

for model_type, fp_type, split_method in product(
    param_grid['model_type'],
    param_grid['fingerprint_type'],
    param_grid['split_method']
):
    config_name = f"{model_type}_{fp_type}_{split_method}"
    print(f"\nTesting: {config_name}")
    
    results = quick_qsar_workflow(
        df,
        smiles_col='SMILES',
        target_col='Activity',
        model_type=model_type,
        fingerprint_type=fp_type,
        split_method=split_method,
        show_plots=False,
        verbose=False,
        random_state=42
    )
    
    results_list.append({
        'configuration': config_name,
        'model_type': model_type,
        'fingerprint': fp_type,
        'split': split_method,
        'r2': results['metrics']['r2'],
        'rmse': results['metrics']['rmse'],
        'mae': results['metrics']['mae']
    })

# Create comparison table
comparison_df = pd.DataFrame(results_list)
comparison_df = comparison_df.sort_values('r2', ascending=False)

print("\n" + "="*80)
print("CONFIGURATION COMPARISON")
print("="*80)
print(comparison_df.to_string(index=False))

# Best configuration
best_config = comparison_df.iloc[0]
print(f"\n✅ Best configuration: {best_config['configuration']}")
print(f"   R² = {best_config['r2']:.3f}")
```

### Integration with Model Persistence

```python
from pharmatoxai.workflows import quick_qsar_workflow
from pharmatoxai.model_persistence import save_model, list_saved_models

# Run workflow
results = quick_qsar_workflow(
    df,
    smiles_col='SMILES',
    target_col='Activity',
    model_type='xgboost'
)

# Save model
save_model(
    results['model'],
    results['data']['X_train'],
    results['data']['X_test'],
    results['data']['y_train'],
    results['data']['y_test'],
    output_path='models',
    model_name='quick_workflow_model',
    metadata={
        'workflow': 'quick_qsar_workflow',
        'metrics': results['metrics']
    }
)

# List all models
models_df = list_saved_models('models')
print("\nSaved Models:")
print(models_df[['model_name', 'model_type', 'n_features']])
```

## Advanced Usage

### Custom Preprocessing in Workflow

```python
from pharmatoxai.workflows import quick_qsar_workflow
from pharmatoxai.curation import standard_smiles
from pharmatoxai.alerts import calculate_alerts

# Pre-filter compounds with structural alerts
df = load_data('compounds.csv')

# Standardize first
df = standard_smiles(df, smiles_col='SMILES')

# Filter using alerts
alerts = calculate_alerts(df['SMILES_clean'])
df_filtered = df[~alerts['PAINS']].copy()

print(f"Filtered out {len(df) - len(df_filtered)} compounds with PAINS alerts")

# Run workflow on filtered data
results = quick_qsar_workflow(
    df_filtered,
    smiles_col='SMILES_clean',  # Use pre-standardized SMILES
    target_col='Activity',
    model_type='xgboost'
)
```

### Workflow with External Validation

```python
from pharmatoxai.workflows import quick_qsar_workflow
from pharmatoxai.inference import predict
from pharmatoxai.evaluation import evaluate_regression_model

# Split data into development and external validation
dev_df = df.sample(frac=0.8, random_state=42)
ext_val_df = df.drop(dev_df.index)

print(f"Development: {len(dev_df)} compounds")
print(f"External validation: {len(ext_val_df)} compounds")

# Run workflow on development set
results = quick_qsar_workflow(
    dev_df,
    smiles_col='SMILES',
    target_col='Activity',
    show_plots=True
)

# Save model temporarily
from pharmatoxai.model_persistence import save_model
save_model(
    results['model'],
    results['data']['X_train'],
    results['data']['X_test'],
    results['data']['y_train'],
    results['data']['y_test'],
    output_path='temp_models',
    model_name='dev_model'
)

# Generate features for external validation
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe

ext_val_df = standard_smiles(ext_val_df, smiles_col='SMILES')
ext_val_feat = generate_fingerprints_dataframe(
    ext_val_df,
    smiles_col='SMILES_clean',
    fp_type='morgan',
    radius=2,
    n_bits=2048
)

# Predict on external validation
X_ext = ext_val_feat.filter(like='MorganFP_')
y_ext = ext_val_df['Activity']

from pharmatoxai.inference import predict
predictions_ext = predict('temp_models/dev_model', X_ext, verbose=False)

# Evaluate external validation
ext_metrics = evaluate_regression_model(
    results['model'], X_ext, y_ext
)

print("\n" + "="*70)
print("EXTERNAL VALIDATION RESULTS")
print("="*70)
print(f"R² = {ext_metrics['r2']:.3f}")
print(f"RMSE = {ext_metrics['rmse']:.3f}")
print(f"MAE = {ext_metrics['mae']:.3f}")
```

## Best Practices

1. **Start with Defaults**: Use default parameters for initial exploration
   ```python
   results = quick_qsar_workflow(df, smiles_col='SMILES', target_col='Activity')
   ```

2. **Use Scaffold Split for Validation**: More realistic performance estimate
   ```python
   results = quick_qsar_workflow(df, split_method='scaffold')
   ```

3. **Enable Hyperparameter Tuning**: Improves model performance
   ```python
   results = quick_qsar_workflow(df, tune=True)
   ```

4. **Save Reports**: Document your results
   ```python
   results = quick_qsar_workflow(df, save_report='reports/model_report.txt')
   ```

5. **Set Random State**: Ensure reproducibility
   ```python
   results = quick_qsar_workflow(df, random_state=42)
   ```

6. **Check Data Quality First**: Validate SMILES before modeling
   ```python
   df = standard_smiles(df, smiles_col='SMILES', remove_invalid=True)
   results = quick_qsar_workflow(df, smiles_col='SMILES_clean')
   ```

7. **Compare Multiple Approaches**: Test different configurations
   ```python
   for model_type in ['xgboost', 'random_forest', 'lasso']:
       results = quick_qsar_workflow(df, model_type=model_type)
   ```

8. **Save Best Models**: Persist models with good performance
   ```python
   if results['metrics']['r2'] > 0.7:
       save_model(results['model'], ...)
   ```

## When to Use Individual Modules Instead

Use individual modules rather than workflows when you need:

1. **Custom Feature Engineering**: Beyond standard fingerprints
   ```python
   # Use featurization module directly
   from pharmatoxai.featurization import generate_fingerprints_dataframe
   ```

2. **Advanced Preprocessing**: Complex data cleaning pipelines
   ```python
   # Use feature_cleaning module for detailed control
   from pharmatoxai.feature_cleaning import DataCleaner
   ```

3. **Complex Model Architectures**: Ensembles or stacking
   ```python
   # Use training module directly
   from pharmatoxai.training import train_qsar_model
   ```

4. **Production Pipelines**: Fine-grained error handling
   ```python
   # Build custom pipeline with individual modules
   ```

5. **Publication Quality**: Detailed analysis and reporting
   ```python
   # Use evaluation module for comprehensive metrics
   from pharmatoxai.evaluation import evaluate_regression_model
   ```

## Troubleshooting

### Workflow fails with "No valid SMILES"

```python
# Pre-validate SMILES
from pharmatoxai.curation import standard_smiles

df_clean = standard_smiles(df, smiles_col='SMILES', remove_invalid=True)
print(f"Valid: {len(df_clean)}/{len(df)}")

# Then run workflow
results = quick_qsar_workflow(df_clean, smiles_col='SMILES_clean')
```

### Low performance results

```python
# Try different configurations
configs = [
    {'model_type': 'xgboost', 'split_method': 'stratified'},
    {'model_type': 'xgboost', 'split_method': 'scaffold'},
    {'model_type': 'random_forest', 'split_method': 'scaffold'},
]

for config in configs:
    results = quick_qsar_workflow(df, **config, show_plots=False)
    print(f"{config}: R² = {results['metrics']['r2']:.3f}")
```

### Memory issues with large datasets

```python
# Use smaller fingerprint size
results = quick_qsar_workflow(
    df,
    fp_n_bits=1024,  # Instead of default 2048
    show_plots=False  # Reduce memory usage
)
```

## Integration with PharmaToxAI Ecosystem

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.workflows import quick_qsar_workflow
from pharmatoxai.model_persistence import save_model
from pharmatoxai.inference import predict

# 1. Quick prototyping
df_train = load_data('training_set.csv')
results = quick_qsar_workflow(df_train)

# 2. Save best model
if results['metrics']['r2'] > 0.6:
    save_model(
        results['model'],
        results['data']['X_train'],
        results['data']['X_test'],
        results['data']['y_train'],
        results['data']['y_test'],
        output_path='models',
        model_name='prototype_v1'
    )

# 3. Deploy for predictions
df_new = load_data('new_compounds.csv')
# ... featurize df_new to get X_new ...
predictions = predict('models/prototype_v1', X_new)
```

## See Also

- [Training Module](training.md) - Detailed training options
- [Evaluation Module](evaluation.md) - Comprehensive evaluation metrics
- [Model Persistence](model_persistence.md) - Saving and loading models
- [Inference Module](inference.md) - Making predictions
- [Data I/O](data_io.md) - Loading and saving data
