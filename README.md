# PharmaToxAI

A modular, reproducible framework for building Quantitative Structure-Activity Relationship (QSAR) and ADMET prediction models in drug discovery.

## Overview

PharmaToxAI provides a comprehensive toolkit for computational drug discovery, enabling researchers to:
- **Curate** chemical data with RDKit-based SMILES standardization and salt stripping
- **Generate** molecular features including Morgan fingerprints and 2D descriptors
- **Clean** datasets using variance filtering and Isolation Forest outlier detection
- **Split** data using stratified or scaffold-based methods
- **Train** models with XGBoost, SVR, and LightGBM with automated hyperparameter tuning
- **Evaluate** predictions with R², RMSE, CCC, and applicability domain analysis
- **Visualize** chemical space using UMAP with Jaccard distance

## Features

### 1. Data Curation (`src/curation`)
- **SMILES Standardization**: Canonicalize molecular structures
- **Salt Stripping**: Remove counter-ions and salts
- **Validation**: Automatic removal of invalid structures

### 2. Feature Generation (`src/features`)
- **Morgan Fingerprints**: Circular fingerprints with configurable radius and size
- **2D Descriptors**: 20+ molecular descriptors including:
  - Lipinski's Rule of Five parameters
  - Physicochemical properties (MW, LogP, TPSA)
  - Structural features (rings, rotatable bonds)

### 3. Data Cleaning (`src/models`)
- **Variance Filtering**: Remove low-variance features
- **Outlier Detection**: Isolation Forest for anomaly detection
- **Missing Value Handling**: Automated cleanup

### 4. Data Splitting
- **Stratified Split**: Ensures balanced target distributions
- **Scaffold Split**: Groups by molecular scaffold for rigorous validation
- **Temporal Split**: Time-based splitting for retrospective studies

### 5. Model Training
- **Algorithms**: XGBoost, Support Vector Regression (SVR), LightGBM
- **Hyperparameter Tuning**: GridSearchCV with cross-validation
- **Reproducibility**: Fixed random seeds throughout

### 6. Model Evaluation
- **Metrics**: R², RMSE, MAE, CCC, Pearson/Spearman correlations
- **Applicability Domain**: Leverage-based domain assessment
- **Visualizations**: Prediction plots, feature importance

### 7. Exploratory Data Analysis
- **UMAP**: Chemical space visualization with Jaccard distance
- **Distribution Analysis**: Target and descriptor distributions
- **Structure-Activity Relationships**: Interactive exploration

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
from src.curation.standardize import curate_smiles_dataframe
from src.features.fingerprints import generate_fingerprints_dataframe
from src.models.splitting import stratified_split
from src.models.training import train_model
from src.models.evaluation import evaluate_model

# 1. Load data
df = pd.read_csv('your_data.csv')

# 2. Curate SMILES
df_curated = curate_smiles_dataframe(df, smiles_column='SMILES')

# 3. Generate features
df_features = generate_fingerprints_dataframe(df_curated, radius=2, n_bits=2048)

# 4. Prepare data
feature_cols = [col for col in df_features.columns if col.startswith('MorganFP_')]
X = df_features[feature_cols]
y = df_features['Activity']

# 5. Split data
X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2)

# 6. Train model
model = train_model(X_train, y_train, model_type='xgboost')

# 7. Evaluate
metrics = evaluate_model(model, X_test, y_test)
```

### Using Jupyter Notebooks

Two comprehensive notebooks are provided:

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
├── src/                            # Main package code
│   ├── __init__.py
│   ├── curation/
│   │   ├── __init__.py
│   │   └── standardize.py          # SMILES standardization & salt removal
│   ├── features/
│   │   ├── __init__.py
│   │   ├── fingerprints.py         # Morgan fingerprint generation
│   │   └── descriptors.py          # 2D molecular descriptors
│   ├── models/
│   │   ├── __init__.py
│   │   ├── cleaning.py             # Variance filter & outlier detection
│   │   ├── splitting.py            # Stratified & scaffold splitting
│   │   ├── training.py             # Model training & GridSearch
│   │   └── evaluation.py           # Metrics & applicability domain
│   └── utils/                      # Utility functions
│       ├── __init__.py
│       ├── dataset_info.py         # Dataset inspection utilities
│       ├── load_data.py            # Data loading utilities
│       ├── preprocessing.py        # Descriptor preprocessing
│       └── splitting.py            # Alternative splitting utilities
├── tests/                          # Test files
│   ├── test_dataset_info.py
│   ├── test_preprocessing.py
│   ├── test_splitting.py
│   └── test_validation.py
├── examples/                       # Example scripts
│   └── example.py                  # Basic usage example
├── notebooks/                      # Jupyter notebooks
│   ├── 01_eda_chemical_space.ipynb
│   └── 02_complete_workflow.ipynb
├── datasets/                       # Example datasets
├── requirements.txt
├── setup.py
└── README.md
```

## Advanced Usage

### Hyperparameter Tuning with GridSearch

```python
from src.models.training import grid_search_cv

# Define parameter grid
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3]
}

# Perform grid search
best_model, best_params = grid_search_cv(
    X_train, y_train,
    model_type='xgboost',
    param_grid=param_grid,
    cv=5
)
```

### Scaffold-Based Splitting

```python
from src.models.splitting import scaffold_split

# Split by molecular scaffold
train_idx, test_idx = scaffold_split(
    df_curated['SMILES'].tolist(),
    y,
    test_size=0.2
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
```

### Applicability Domain Assessment

```python
from src.models.evaluation import applicability_domain

# Assess applicability domain
leverages, inside_domain = applicability_domain(
    X_train, X_test, threshold=3.0
)

# Filter predictions within domain
reliable_predictions = y_pred[inside_domain]
```

### Data Cleaning Pipeline

```python
from src.models.cleaning import variance_filter, outlier_detection

# Remove low-variance features
X_filtered, selected_features = variance_filter(X, threshold=0.01)

# Detect and remove outliers
X_clean, y_clean, inlier_mask = outlier_detection(
    X_filtered, y, contamination=0.1
)
```

## Best Practices

1. **Always curate your data** before feature generation
2. **Use scaffold splitting** for rigorous model validation
3. **Check applicability domain** before trusting predictions
4. **Perform cross-validation** to assess model stability
5. **Document your workflow** for reproducibility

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
