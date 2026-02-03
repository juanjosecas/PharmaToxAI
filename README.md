# PharmaToxAI

A modular, reproducible framework for building Quantitative Structure-Activity Relationship (QSAR) and ADMET prediction models in drug discovery.

## Overview

PharmaToxAI provides a comprehensive toolkit for computational drug discovery, enabling researchers to:
- **Load** datasets from multiple file formats (CSV, TSV, Parquet, Excel)
- **Curate** chemical data with RDKit-based SMILES standardization and salt stripping
- **Generate** molecular features including Morgan fingerprints, MACCS keys, and 2D descriptors
- **Clean** datasets using variance filtering, correlation analysis, and Isolation Forest outlier detection
- **Split** data using stratified, scaffold-based, or combined methods
- **Train** models with XGBoost, LightGBM, Random Forest, SVR, Ridge, Lasso, and CatBoost
- **Evaluate** predictions with R², RMSE, CCC, and applicability domain analysis
- **Analyze** chemical space using PCA, t-SNE, UMAP, and k-means clustering
- **Detect** structural alerts, reactive warheads, and drug-likeness violations

## Features

### 1. Data Loading (`data_io`)
- **Multi-format Support**: CSV, TSV, Parquet, Excel, Pickle, HDF5
- **Auto-detection**: Automatic separator detection for delimited files
- **Validation**: Built-in DataFrame validation

### 2. SMILES Standardization (`curation`)
- **Chemical Curation**: Metal disconnection, fragment selection, normalization
- **Tautomer Canonicalization**: Canonical tautomer selection
- **Deduplication**: Handle duplicate SMILES with multiple aggregation strategies
- **Stereochemistry**: Configurable stereochemistry preservation

### 3. Feature Generation (`featurization`)
- **Fingerprints**: Morgan fingerprints and MACCS keys
- **2D Descriptors**: 20+ molecular descriptors including:
  - Lipinski's Rule of Five parameters
  - Physicochemical properties (MW, LogP, TPSA)
  - Structural features (rings, rotatable bonds, aromatic fraction)
  - Custom descriptors (HBA/HBD ratio, Veber violations)

### 4. Chemical Alerts (`alerts`)
- **Drug-likeness Rules**: Lipinski and Veber violations
- **Structural Alerts**: PAINS-like substructures, reactive groups
- **Covalent Warheads**: Michael acceptors, epoxides, alkyl halides, etc.
- **Scaffold Detection**: Common aromatic and heterocyclic cores

### 5. Feature Cleaning (`feature_cleaning`)
- **Descriptor Cleaning**: Remove NaN, inf, low-variance, and correlated features
- **Outlier Detection**: Isolation Forest for anomaly detection
- **Missing Value Handling**: Flexible strategies for incomplete data
- **VIF Analysis**: Variance Inflation Factor for multicollinearity detection

### 6. Endpoint Discretization (`discretization`)
- **Binary Classification**: Convert continuous values to two classes using threshold
- **Multiclass Binning**: Create multiple classes with custom boundaries
- **Quantile-Based Bins**: Data-driven equal-frequency binning
- **NaN Preservation**: Missing values maintained in output
- **Custom Labels**: String labels for interpretable categories

### 7. Dataset Splitting (`splitting`)
- **Stratified Split**: Ensures balanced target distributions via quantile binning
- **Scaffold Split**: Bemis-Murcko scaffold-based splitting for rigorous validation
- **Combined Split**: Scaffold separation with stratification
- **Random Split**: Standard random train-test split

### 8. Model Training (`training`)
- **Algorithms**: XGBoost, LightGBM, Random Forest, SVR, Ridge, Lasso, CatBoost, Linear Regression
- **Hyperparameter Tuning**: GridSearchCV with cross-validation
- **Cross-Validation**: K-fold and Leave-One-Out cross-validation
- **Reproducibility**: Fixed random seeds throughout

### 9. Model Evaluation (`evaluation`)
- **Regression Metrics**: R², RMSE, MAE, CCC, Pearson/Spearman correlations
- **Applicability Domain**: Hotelling T², Mahalanobis distance, k-NN distance
- **Classification Metrics**: Accuracy, Precision, Recall, F1, AUC
- **Prediction Intervals**: Ensemble-based uncertainty estimation

### 10. Exploratory Data Analysis (`eda`)
- **Dataset Inspection**: Column configuration and target summaries
- **Variable Inspection**: Automatic detection and summarization of continuous/categorical variables
- **Correlation Analysis**: Pearson, Spearman, and Kendall correlation matrices
- **Dimensionality Reduction**: PCA, t-SNE, UMAP
- **Clustering**: K-means with automatic cluster number selection
- **Chemical Space**: Fingerprint-based embeddings with Jaccard distance
- **Scaffold Visualization**: Bemis-Murcko scaffold extraction and visualization

## Installation

```bash
# Clone the repository
git clone https://github.com/juanjosecas/PharmaToxAI.git
cd PharmaToxAI

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python >= 3.8
- RDKit >= 2023.3.1
- scikit-learn >= 1.3.0
- XGBoost >= 2.0.0
- LightGBM >= 4.0.0
- UMAP-learn >= 0.5.3
- pandas, numpy, matplotlib, seaborn

## Quick Start

### Basic Workflow

```python
import pandas as pd
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import stdsmi
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import stratified_split
from pharmatoxai.training import train_model
from pharmatoxai.evaluation import evaluate_model

# 1. Load data
df = load_data('your_data.csv')

# 2. Curate SMILES (standardize and deduplicate)
df_curated = stdsmi(df, smiles_col='SMILES', keep_stereo=True, tautomers=True)

# 3. Generate features
df_features = generate_fingerprints_dataframe(
    df_curated,
    smiles_col='SMILES_clean',
    radius=2,
    n_bits=2048,
    type='morgan'
)

# 4. Prepare data
feature_cols = [col for col in df_features.columns if col.startswith('MorganFP_')]
X = df_features[feature_cols]
y = df_features['Activity']

# 5. Split data (stratified)
train_idx, test_idx, train_df, test_df = stratified_split(
    df_features,
    target_col='Activity',
    test_size=0.2,
    n_bins=10
)

# 6. Train model
model = train_model(
    train_df[feature_cols],
    train_df['Activity'],
    model_type='xgboost'
)

# 7. Evaluate
metrics = evaluate_model(model, test_df[feature_cols], test_df['Activity'])
print(metrics)
```

### Using Jupyter Notebooks

Three comprehensive notebooks are provided:

0. **`notebooks/00_basic_framework_test.ipynb`**: Basic framework testing
   - Simple demonstration of all core capabilities
   - Classification task (Blood-Brain Barrier permeability)
   - Regression task (water solubility prediction)
   - Step-by-step explanations for beginners

1. **`notebooks/01_eda_chemical_space.ipynb`**: Exploratory data analysis
   - Chemical space visualization with UMAP
   - Descriptor distribution analysis
   - Structure-activity exploration

2. **`notebooks/02_complete_workflow.ipynb`**: Complete QSAR workflow
   - Data curation and cleaning
   - Feature engineering
   - Model training and evaluation
   - Applicability domain assessment

```bash
# Launch Jupyter
jupyter notebook notebooks/
```

## Project Structure

```
PharmaToxAI/
├── src/
│   └── pharmatoxai/
│       ├── __init__.py
│       ├── data_io.py               # Multi-format data loading
│       ├── curation.py              # SMILES standardization & curation
│       ├── featurization.py         # Descriptors and fingerprints
│       ├── feature_cleaning.py      # Descriptor preprocessing and cleaning
│       ├── discretization.py        # Continuous to categorical conversion
│       ├── alerts.py                # Chemical alerts & structural flags
│       ├── splitting.py             # Train-test splitting strategies
│       ├── training.py              # Model training & GridSearch
│       ├── evaluation.py            # Metrics & applicability domain
│       └── eda.py                   # EDA, plots, scaffolds
├── notebooks/
│   ├── 00_basic_framework_test.ipynb
│   ├── 01_eda_chemical_space.ipynb
│   └── 02_complete_workflow.ipynb
├── datasets/                         # Example datasets
├── requirements.txt
├── setup.py
└── README.md
```

## Advanced Usage

### Scaffold-Based Splitting

```python
from pharmatoxai.splitting import scaffold_split
from pharmatoxai.eda import smiles_to_mols

# Add molecule column
df['mol'] = smiles_to_mols(df['SMILES_clean'])

# Split by molecular scaffold
train_idx, test_idx, train_df, test_df = scaffold_split(
    df,
    mol_col='mol',
    test_size=0.2
)
```

### Applicability Domain Assessment

```python
from pharmatoxai.evaluation import scale_train_test, calibrate_ad_thresholds, applicability_domain_flags

# Scale features
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)

# Calibrate thresholds on training set
thresholds = calibrate_ad_thresholds(Z_train, alpha=0.975, k=5)

# Assess applicability domain for test set
ad_flags = applicability_domain_flags(Z_train, Z_test, thresholds, k=5)

# Flag out-of-domain predictions
ad_flags['AD_violations'] = ad_flags[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1)
ad_flags['OOD'] = ad_flags['AD_violations'] >= 2

# Filter predictions within domain
reliable_predictions = y_pred[~ad_flags['OOD']]
```

### Converting Continuous Endpoints to Classification Targets

```python
from pharmatoxai.discretization import discretize_endpoint

# Binary classification (e.g., high vs low clearance)
df['clearance_class'] = discretize_endpoint(
    df['clearance_ml_min_kg'],
    strategy='binary',
    thresholds=[30],
    labels=['Low', 'High']
)

# Multiclass with domain-specific thresholds
df['halflife_category'] = discretize_endpoint(
    df['half_life_hours'],
    strategy='multiclass',
    thresholds=[4, 12, 24],
    labels=['Too_Short', 'Optimal', 'Long', 'Very_Long']
)

# Quantile-based bins (data-driven)
df['bioavail_quartile'] = discretize_endpoint(
    df['bioavailability_percent'],
    strategy='quantile',
    thresholds=[4]  # 4 equal-frequency bins
)

# NaN values are preserved automatically
# Can now use as classification targets for QSAR
```

### Feature Cleaning Pipeline

```python
from pharmatoxai.feature_cleaning import clean_descriptors, DataCleaner

# Clean descriptors
X_clean = clean_descriptors(
    X,
    var_threshold=0.01,
    corr_threshold=0.95,
    vif_threshold=10.0
)

# Train/test oriented cleaning
cleaner = DataCleaner(smiles_col='SMILES', target_col='Activity')
df_features = cleaner.load_features(train_df, test_df)
_, results = cleaner.run_pipeline(df_features, impute=True, variance=True, correlation=True, outliers=True)
```

### Chemical Space Exploration

```python
from pharmatoxai.eda import chemical_space_embedding, run_kmeans, plot_scatter

# Generate UMAP embedding
embedding = chemical_space_embedding(X_fingerprints, method='umap', metric='jaccard')

# Cluster molecules
clusters = run_kmeans(embedding, n_clusters=5)

# Visualize
plot_scatter(embedding['Dim1'], embedding['Dim2'], color=clusters)
```

### Structural Alerts

```python
from pharmatoxai.alerts import calculate_alerts

# Calculate all alerts for a molecule
alerts = calculate_alerts('CC(=O)Oc1ccccc1C(=O)O')  # Aspirin

# Check specific alerts
print(f"Lipinski violations: {alerts['LipinskiViolations']}")
print(f"Contains Michael acceptor: {alerts['MichaelAcceptor']}")
print(f"Contains benzene: {alerts['Benzene']}")
```

## Best Practices

1. **Always curate your data** using `stdsmi()` before feature generation
2. **Use scaffold splitting** for rigorous model validation (avoids data leakage)
3. **Check applicability domain** before trusting predictions on new molecules
4. **Perform cross-validation** to assess model stability and generalization
5. **Clean descriptors** to remove low-variance, correlated, and multicollinear features
6. **Evaluate structural alerts** to identify potentially reactive or problematic compounds
7. **Document your workflow** for reproducibility and transparency

## Documentation

### Complete API Documentation

📚 **[API Reference](docs/API_REFERENCE.md)** - Complete module index with quick start guide

📖 **[Documentation Index](docs/README.md)** - Navigate to specific module documentation

**Module Documentation:**
- **[data_io](docs/data_io.md)** - Load and save datasets
- **[curation](docs/curation.md)** - SMILES standardization
- **[featurization](docs/featurization.md)** - Molecular descriptors and fingerprints
- **[alerts](docs/alerts.md)** - Chemical alerts and structural flags
- **[feature_cleaning](docs/feature_cleaning.md)** - Descriptor preprocessing
- **[discretization](docs/discretization.md)** - Continuous to categorical conversion
- **[splitting](docs/splitting.md)** - Train/test splitting strategies
- **[training](docs/training.md)** - Model training and hyperparameter tuning
- **[evaluation](docs/evaluation.md)** - Metrics and applicability domain
- **[eda](docs/eda.md)** - Exploratory data analysis
- **[inference](docs/inference.md)** - Making predictions with trained models
- **[model_persistence](docs/model_persistence.md)** - Saving and loading models
- **[workflows](docs/workflows.md)** - End-to-end integrated workflows

### OECD QSAR Reporting

📄 **[docs/OECD_QSAR_REPORTS.md](docs/OECD_QSAR_REPORTS.md)** - Guidelines for regulatory compliance:
- OECD QSAR validation principles
- QMRF template structure and requirements
- Step-by-step mapping of PharmaToxAI outputs to QMRF sections

## Citation

If you use PharmaToxAI in your research, please cite:

```
PharmaToxAI: A Modular Framework for QSAR/ADMET Modeling
Repository: https://github.com/juanjosecas/PharmaToxAI
```

## License

See LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions and feedback, please open an issue on GitHub.
