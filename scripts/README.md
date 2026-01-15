# PharmaToxAI Examples

Minimal working examples demonstrating the QSAR/QSPR modeling pipeline.

## CLI Utilities (sin notebooks)

### Curación de SMILES
```bash
python cli_curate.py --input data/raw.csv --output data/curated.csv --smiles-col SMILES
```

### Featurización (fingerprints/descriptores)
```bash
python cli_featurize.py --input data/curated.csv --output data/features.csv --smiles-col SMILES_clean --feature-type morgan
```

### EDA rápido
```bash
python cli_eda.py --input data/curated.csv --smiles-col SMILES_clean --target-col Activity --output-dir reports/eda
```

### Entrenamiento (regresión/clasificación)
```bash
python cli_train.py --input data/features.csv --target-col Activity --task regression --model-type random_forest --output-dir models/qsr_run
```

### Inferencia
```bash
python cli_inference.py --model-path models/qsr_run/trained_model --input data/new_features.csv --output predictions.csv
```

## Regression Example

```bash
python example_regression_pipeline.py
```

Demonstrates:
- Training regression models (Random Forest, XGBoost, Extra Trees, etc.)
- Overfitting detection with train/test comparison
- Cross-validation for robust model assessment
- Complete experiment persistence with datasets

## Classification Example

```bash
python example_classification_pipeline.py
```

Demonstrates:
- Training classification models with automatic label encoding
- Class imbalance detection and warnings
- Overfitting detection
- Confusion matrix analysis
- Complete experiment persistence

## Supported Models

### Regression
- `random_forest` - Fast baseline, handles non-linearities
- `extra_trees` - Similar to RF but faster
- `gradient_boosting` - Sequential boosting (slower but often best)
- `xgboost` - Fast gradient boosting with parallelization
- `lightgbm` - Very fast, memory efficient
- `elasticnet` - Linear model with L1+L2 regularization
- `svr` - Support Vector Regression (SLOW on large datasets)

### Classification
- `random_forest` - Fast baseline
- `extra_trees` - Faster than RF
- `gradient_boosting` - Sequential boosting
- `xgboost` - Fast gradient boosting
- `lightgbm` - Very fast
- `logistic` - Interpretable baseline
- `svc` - Support Vector Classifier (SLOW on large datasets)

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

Or minimal set:
```bash
pip install numpy pandas scikit-learn xgboost lightgbm scipy
```
