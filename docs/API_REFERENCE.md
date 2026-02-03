# PharmaToxAI API Reference

Complete reference for all PharmaToxAI modules and functions. This document provides a comprehensive index of all available functionality organized by workflow stage.

## Quick Start

Minimal example for QSAR modeling:

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import scaffold_split
from pharmatoxai.training import train_qsar_model
from pharmatoxai.evaluation import evaluate_regression_model
from pharmatoxai.model_persistence import save_model

# 1. Load data
df = load_data('molecules.csv')

# 2. Standardize SMILES
df = standard_smiles(df, smiles_col='SMILES', remove_invalid=True)

# 3. Generate fingerprints
df_feat = generate_fingerprints_dataframe(
    df, smiles_col='SMILES_clean', fp_type='morgan', radius=2, n_bits=2048
)

# 4. Split data
train_idx, test_idx, train_df, test_df = scaffold_split(
    df, smiles_col='SMILES_clean', test_size=0.2, random_state=42
)

# 5. Prepare features and target
X_train = df_feat.loc[train_idx].filter(like='MorganFP_')
X_test = df_feat.loc[test_idx].filter(like='MorganFP_')
y_train = df.loc[train_idx, 'Activity']
y_test = df.loc[test_idx, 'Activity']

# 6. Train model
model = train_qsar_model(X_train, y_train, model_type='xgboost', tune=True)

# 7. Evaluate
metrics = evaluate_regression_model(model, X_test, y_test)
print(f"R² = {metrics['r2']:.3f}, RMSE = {metrics['rmse']:.3f}")

# 8. Save model
save_model(model, X_train, X_test, y_train, y_test, 
           output_path='models', model_name='my_qsar_model')
```

Or use the integrated workflow:

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.workflows import quick_qsar_workflow

df = load_data('molecules.csv')
results = quick_qsar_workflow(
    df, smiles_col='SMILES', target_col='Activity',
    model_type='xgboost', split_method='scaffold'
)
print(f"R² = {results['metrics']['r2']:.3f}")
```

## Module Overview

PharmaToxAI modules are organized by workflow stage:

### Core Modules (Standard Workflow Order)

1. **[data_io](data_io.md)** - Load and save datasets in various formats
2. **[curation](curation.md)** - Standardize and validate SMILES strings
3. **[featurization](featurization.md)** - Generate molecular descriptors and fingerprints
4. **[feature_cleaning](feature_cleaning.md)** - Remove low-variance and correlated features
5. **[splitting](splitting.md)** - Create train/test splits (random, stratified, scaffold)
6. **[training](training.md)** - Train QSAR models with hyperparameter tuning
7. **[evaluation](evaluation.md)** - Evaluate models and calculate performance metrics
8. **[model_persistence](model_persistence.md)** - Save and load trained models
9. **[inference](inference.md)** - Make predictions with saved models

### Specialized Modules

10. **[alerts](alerts.md)** - Calculate structural alerts (PAINS, BMS, Lilly, etc.)
11. **[eda](eda.md)** - Exploratory data analysis and visualization
12. **[discretization](discretization.md)** - Convert continuous to categorical labels
13. **[workflows](workflows.md)** - End-to-end integrated workflows

## Typical Workflow Order

The standard QSAR/QSPR modeling workflow follows this sequence:

```
1. Data I/O       →  Load molecular data
2. Curation       →  Standardize SMILES, validate structures
3. Featurization  →  Generate molecular fingerprints/descriptors
4. Cleaning       →  Remove problematic features
5. Splitting      →  Create train/test sets
6. Training       →  Build predictive model
7. Evaluation     →  Assess model performance
8. Persistence    →  Save model and artifacts
9. Inference      →  Predict on new molecules
```

## Module Summaries

### Data I/O Module

**Purpose**: Load and save datasets in various formats

**Key Functions**:
- `load_data()` - Load CSV, TSV, Parquet, Excel, HDF5, Pickle files
- `save_data()` - Save DataFrames to various formats
- `detect_separator()` - Auto-detect CSV/TSV separator
- `validate_dataframe()` - Validate DataFrame structure

**Documentation**: [data_io.md](data_io.md)

### Curation Module

**Purpose**: Standardize molecular structures and filter invalid SMILES

**Key Functions**:
- `standard_smiles()` - Complete standardization pipeline
- `stdsmi()` - Alias for standard_smiles
- `sanitize_mol()` - RDKit molecule sanitization
- `neutralize_charges()` - Remove charges from molecules
- `remove_stereochemistry()` - Strip stereo information
- `validate_smiles()` - Check SMILES validity

**Documentation**: [curation.md](curation.md)

### Featurization Module

**Purpose**: Generate molecular descriptors and fingerprints

**Key Functions**:
- `generate_fingerprints_dataframe()` - Generate fingerprints for DataFrame
- `compute_morgan_fingerprints()` - Morgan (ECFP) fingerprints
- `compute_rdkit_fingerprints()` - RDKit topological fingerprints
- `compute_maccs_keys()` - MACCS structural keys (166 bits)
- `smiles_to_fingerprint()` - Single SMILES to fingerprint

**Supported Fingerprints**:
- Morgan (ECFP) - Circular fingerprints with configurable radius
- RDKit - Topological path-based fingerprints
- MACCS - 166-bit structural keys

**Documentation**: [featurization.md](featurization.md)

### Feature Cleaning Module

**Purpose**: Remove low-variance and highly correlated features

**Key Functions**:
- `DataCleaner` class - Complete feature cleaning pipeline
- `remove_low_variance()` - Remove near-constant features
- `remove_correlated_features()` - Remove highly correlated features
- `clean_descriptors()` - Convenience function for complete cleaning

**Documentation**: [feature_cleaning.md](feature_cleaning.md)

### Splitting Module

**Purpose**: Create train/test splits with various strategies

**Key Functions**:
- `random_split()` - Simple random split
- `stratified_split()` - Stratified split (preserve target distribution)
- `scaffold_split()` - Split by molecular scaffold (more realistic)
- `cluster_split()` - Split by chemical similarity clusters

**Recommended**: Use `scaffold_split()` for rigorous validation to avoid data leakage.

**Documentation**: [splitting.md](splitting.md)

### Training Module

**Purpose**: Train QSAR/QSPR models with automatic hyperparameter tuning

**Key Functions**:
- `train_qsar_model()` - Unified training function with tuning
- `train_regression_model()` - Regression-specific training
- `train_classification_model()` - Classification-specific training
- `cross_validate_model()` - K-fold cross-validation

**Supported Models**:
- XGBoost (`xgboost`)
- LightGBM (`lgbm`)
- Random Forest (`random_forest`)
- Support Vector Regression/Classification (`svr`, `svc`)
- Lasso (`lasso`)
- Ridge (`ridge`)
- ElasticNet (`elasticnet`)

**Documentation**: [training.md](training.md)

### Evaluation Module

**Purpose**: Calculate performance metrics and create evaluation plots

**Key Functions**:
- `evaluate_regression_model()` - Regression metrics (R², RMSE, MAE, etc.)
- `evaluate_classification_model()` - Classification metrics (accuracy, F1, AUC, etc.)
- `applicability_domain()` - Check if predictions are reliable
- `calculate_enrichment()` - Enrichment analysis for virtual screening
- `plot_predictions()` - Predicted vs actual plot
- `plot_residuals()` - Residual analysis plots

**Documentation**: [evaluation.md](evaluation.md)

### Model Persistence Module

**Purpose**: Save and load complete model experiments

**Key Functions**:
- `save_model()` - Save model with all artifacts
- `load_model()` - Load saved model
- `save_pipeline()` - Save sklearn pipelines
- `load_pipeline()` - Load saved pipelines
- `list_saved_models()` - List all saved models
- `export_model_summary()` - Generate human-readable summary
- `delete_model()` - Delete saved model

**What Gets Saved**:
- Trained model (pickle format)
- Train/test data (CSV)
- Preprocessing scaler (if used)
- Cross-validation results (if available)
- Applicability domain info (if computed)
- Comprehensive metadata (JSON)

**Documentation**: [model_persistence.md](model_persistence.md)

### Inference Module

**Purpose**: Make predictions with saved models

**Key Functions**:
- `predict()` - Make predictions on new data
- `batch_predict()` - Process multiple batches
- `load_and_predict()` - Load model and predict in one step
- `predict_with_uncertainty()` - Predictions with uncertainty estimation
- `get_model_info()` - Get model metadata
- `validate_features()` - Validate input features
- `load_ensemble_models()` - Load multiple models for ensemble
- `predict_ensemble()` - Ensemble predictions (regression)
- `predict_ensemble_classification()` - Ensemble predictions (classification)

**Documentation**: [inference.md](inference.md)

### Alerts Module

**Purpose**: Calculate structural alerts for filtering

**Key Functions**:
- `calculate_alerts()` - Calculate all structural alerts
- `check_pains()` - PAINS (Pan-Assay Interference) alerts
- `check_bms()` - BMS (Bristol-Myers Squibb) alerts
- `check_lilly()` - Lilly MedChem alerts
- `check_reactive()` - Reactive/unstable groups

**Use Cases**:
- Filter compounds before modeling
- Flag potentially problematic structures
- Prioritize compounds for synthesis

**Documentation**: [alerts.md](alerts.md)

### EDA Module

**Purpose**: Exploratory data analysis and visualization

**Key Functions**:
- `plot_chemical_space()` - Visualize chemical space with UMAP/t-SNE
- `plot_target_distribution()` - Target variable distribution
- `plot_correlation_matrix()` - Feature correlation heatmap
- `analyze_scaffolds()` - Analyze molecular scaffolds
- `plot_descriptor_distributions()` - Descriptor value distributions

**Documentation**: [eda.md](eda.md)

### Discretization Module

**Purpose**: Convert continuous values to categorical labels

**Key Functions**:
- `discretize_target()` - Convert continuous to categorical
- `binarize_target()` - Convert to binary (active/inactive)
- `apply_custom_thresholds()` - Custom threshold-based discretization

**Use Cases**:
- Convert IC50 to active/inactive classification
- Create multi-class toxicity labels
- Balance datasets by discretizing into bins

**Documentation**: [discretization.md](discretization.md)

### Workflows Module

**Purpose**: End-to-end integrated workflows for rapid prototyping

**Key Functions**:
- `quick_qsar_workflow()` - Complete QSAR pipeline in one function
- `compare_models_visual()` - Visual comparison of multiple models

**Use Cases**:
- Quick dataset exploration
- Rapid prototyping
- Model selection
- Teaching and demonstrations

**Documentation**: [workflows.md](workflows.md)

## Function Quick Reference

### Data Loading and Saving
```python
from pharmatoxai.data_io import load_data, save_data

df = load_data('molecules.csv')  # Auto-detect format
save_data(df, 'output.parquet')  # Save as Parquet
```

### SMILES Standardization
```python
from pharmatoxai.curation import standard_smiles

df = standard_smiles(
    df, smiles_col='SMILES',
    keep_stereo=True, neutralize=False, remove_invalid=True
)
```

### Fingerprint Generation
```python
from pharmatoxai.featurization import generate_fingerprints_dataframe

df_feat = generate_fingerprints_dataframe(
    df, smiles_col='SMILES_clean',
    fp_type='morgan', radius=2, n_bits=2048
)
```

### Feature Cleaning
```python
from pharmatoxai.feature_cleaning import clean_descriptors

X_clean = clean_descriptors(
    X, variance_threshold=0.01, correlation_threshold=0.95
)
```

### Train/Test Splitting
```python
from pharmatoxai.splitting import scaffold_split

train_idx, test_idx, train_df, test_df = scaffold_split(
    df, smiles_col='SMILES_clean', test_size=0.2, random_state=42
)
```

### Model Training
```python
from pharmatoxai.training import train_qsar_model

model = train_qsar_model(
    X_train, y_train,
    model_type='xgboost', tune=True, random_state=42
)
```

### Model Evaluation
```python
from pharmatoxai.evaluation import evaluate_regression_model

metrics = evaluate_regression_model(model, X_test, y_test)
print(f"R² = {metrics['r2']:.3f}")
```

### Model Persistence
```python
from pharmatoxai.model_persistence import save_model, load_model

# Save
save_model(model, X_train, X_test, y_train, y_test,
           output_path='models', model_name='my_model')

# Load
loaded = load_model('models/my_model')
model = loaded['model']
```

### Making Predictions
```python
from pharmatoxai.inference import predict

predictions = predict('models/my_model', X_new)
```

### Structural Alerts
```python
from pharmatoxai.alerts import calculate_alerts

alerts = calculate_alerts(df['SMILES_clean'])
df_filtered = df[~alerts['PAINS']]  # Remove PAINS
```

### Applicability Domain
```python
from pharmatoxai.evaluation import applicability_domain

ad_flags, ad_thresholds, artifacts = applicability_domain(
    X_train, X_test, alpha=0.975
)
print(f"Inside AD: {ad_flags['inside_AD'].sum()}/{len(ad_flags)}")
```

## Complete Example Workflows

### Regression QSAR Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.feature_cleaning import clean_descriptors
from pharmatoxai.splitting import scaffold_split
from pharmatoxai.training import train_qsar_model
from pharmatoxai.evaluation import evaluate_regression_model, applicability_domain
from pharmatoxai.model_persistence import save_model

# 1. Load data
df = load_data('solubility_data.csv')
print(f"Loaded: {len(df)} compounds")

# 2. Curate SMILES
df = standard_smiles(df, smiles_col='SMILES', remove_invalid=True)
print(f"Valid: {len(df)} compounds")

# 3. Generate fingerprints
df_feat = generate_fingerprints_dataframe(
    df, smiles_col='SMILES_clean',
    fp_type='morgan', radius=2, n_bits=2048
)

# 4. Clean features
X = df_feat.filter(like='MorganFP_')
X_clean = clean_descriptors(X, variance_threshold=0.01, correlation_threshold=0.95)
print(f"Features: {X.shape[1]} → {X_clean.shape[1]}")

# 5. Split data (scaffold split for realistic validation)
train_idx, test_idx, _, _ = scaffold_split(
    df, smiles_col='SMILES_clean', test_size=0.2, random_state=42
)
X_train, X_test = X_clean.iloc[train_idx], X_clean.iloc[test_idx]
y_train, y_test = df.iloc[train_idx]['LogS'], df.iloc[test_idx]['LogS']

# 6. Train model
model = train_qsar_model(
    X_train, y_train,
    model_type='xgboost',
    tune=True,
    random_state=42
)

# 7. Evaluate
metrics = evaluate_regression_model(model, X_test, y_test)
print(f"\nTest Set Performance:")
print(f"  R² = {metrics['r2']:.3f}")
print(f"  RMSE = {metrics['rmse']:.3f}")
print(f"  MAE = {metrics['mae']:.3f}")

# 8. Applicability domain
ad_flags, ad_thresholds, _ = applicability_domain(X_train, X_test)
print(f"\nApplicability Domain:")
print(f"  Inside AD: {ad_flags['inside_AD'].sum()}/{len(ad_flags)}")

# 9. Save model
save_model(
    model, X_train, X_test, y_train, y_test,
    output_path='models',
    model_name='LogS_XGBoost_Morgan',
    ad_flags=ad_flags,
    ad_thresholds=ad_thresholds,
    metadata={
        'endpoint': 'LogS (water solubility)',
        'fingerprint': 'Morgan (r=2, n_bits=2048)',
        'split': 'Scaffold',
        'metrics': metrics
    }
)
```

### Classification Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import stratified_split
from pharmatoxai.training import train_classification_model
from pharmatoxai.evaluation import evaluate_classification_model
from pharmatoxai.model_persistence import save_model

# Load and preprocess
df = load_data('toxicity_data.csv')
df = standard_smiles(df, smiles_col='SMILES', remove_invalid=True)

# Generate features
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')
X = df_feat.filter(like='MorganFP_')
y = df['toxic']  # Binary: 0 or 1

# Split (stratified to preserve class balance)
train_idx, test_idx, _, _ = stratified_split(
    df, target_col='toxic', test_size=0.2, random_state=42
)
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# Train classifier
model = train_classification_model(
    X_train, y_train,
    model_type='xgboost',
    tune=True,
    random_state=42
)

# Evaluate
metrics = evaluate_classification_model(model, X_test, y_test)
print(f"Accuracy: {metrics['accuracy']:.3f}")
print(f"F1 Score: {metrics['f1_score']:.3f}")
print(f"AUC-ROC: {metrics['auc_roc']:.3f}")

# Save
save_model(
    model, X_train, X_test, y_train, y_test,
    output_path='models',
    model_name='Toxicity_XGBoost_Classifier'
)
```

### Prediction on New Molecules

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.inference import predict
from pharmatoxai.evaluation import applicability_domain
from pharmatoxai.model_persistence import load_model

# Load new molecules
df_new = load_data('new_molecules.csv')

# Preprocess (must match training!)
df_new = standard_smiles(df_new, smiles_col='SMILES')

# Generate fingerprints (same parameters as training)
df_new_feat = generate_fingerprints_dataframe(
    df_new, smiles_col='SMILES_clean',
    fp_type='morgan', radius=2, n_bits=2048
)
X_new = df_new_feat.filter(like='MorganFP_')

# Check applicability domain
loaded = load_model('models/LogS_XGBoost_Morgan', load_data=True)
X_train = loaded['X_train']

ad_flags, _, _ = applicability_domain(X_train, X_new)

# Predict
predictions = predict('models/LogS_XGBoost_Morgan', X_new)

# Add results to dataframe
df_new['predicted_LogS'] = predictions
df_new['inside_AD'] = ad_flags['inside_AD']
df_new['reliable'] = df_new['inside_AD']

print(f"\nPrediction Summary:")
print(f"  Total: {len(df_new)} molecules")
print(f"  Inside AD: {df_new['reliable'].sum()}")
print(f"  Outside AD (unreliable): {(~df_new['reliable']).sum()}")

# Save results
from pharmatoxai.data_io import save_data
save_data(df_new, 'predictions_with_AD.csv')
```

## Common Patterns

### Pattern 1: Quick Exploration
```python
from pharmatoxai.workflows import quick_qsar_workflow

results = quick_qsar_workflow(
    df, smiles_col='SMILES', target_col='Activity',
    model_type='xgboost', show_plots=True
)
```

### Pattern 2: Rigorous Validation
```python
# Use scaffold split + applicability domain
train_idx, test_idx, _, _ = scaffold_split(df, smiles_col='SMILES_clean')
# ... train model ...
ad_flags, _, _ = applicability_domain(X_train, X_test)
```

### Pattern 3: Model Comparison
```python
from pharmatoxai.workflows import compare_models_visual

models = {
    'XGBoost': xgb_model,
    'Random Forest': rf_model,
    'Lasso': lasso_model
}
comparison = compare_models_visual(models, X_test, y_test)
```

### Pattern 4: Production Deployment
```python
# Save with metadata
save_model(model, X_train, X_test, y_train, y_test,
           output_path='models', model_name='production_v1',
           metadata={'version': '1.0', 'validated': True})

# Load and predict
predictions = predict('models/production_v1', X_new)
```

## Tips and Best Practices

1. **Always use scaffold split** for realistic performance estimates
2. **Check applicability domain** before trusting predictions
3. **Standardize SMILES** before generating fingerprints
4. **Clean features** to remove noise and correlations
5. **Use hyperparameter tuning** (`tune=True`) for best performance
6. **Set random_state** for reproducibility
7. **Save models with metadata** for traceability
8. **Validate features** before making predictions
9. **Calculate structural alerts** to filter problematic compounds
10. **Use ensemble methods** for critical predictions

## Additional Resources

- **Module Documentation**: Detailed documentation for each module (see links above)
- **Example Notebooks**: `/notebooks/` directory contains complete examples
- **Project README**: `/README.md` for installation and setup
- **Contributing Guide**: `/CONTRIBUTING.md` for development guidelines

## Getting Help

If you encounter issues:
1. Check the specific module documentation
2. Review example notebooks for usage patterns
3. Verify that input data format matches expectations
4. Check for missing or invalid SMILES
5. Ensure feature consistency between training and prediction

## Version Information

This API reference corresponds to the current version of PharmaToxAI. For specific version requirements and compatibility, see `requirements.txt`.
