# PharmaToxAI Examples

Minimal working examples demonstrating the QSAR/QSPR modeling pipeline.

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
