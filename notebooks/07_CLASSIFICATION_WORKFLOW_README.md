# Classification Training and Validation Workflow

## Overview

**Notebook**: `07_Classification_Training_Validation.ipynb`

This notebook provides a complete, production-ready workflow for training and validating classification models in QSAR/ADMET research using the PharmaToxAI framework.

## Purpose

Train and validate classification models when you already have:
- ✅ Pre-split train and test datasets
- ✅ Cleaned and standardized SMILES
- ✅ Generated molecular descriptors or fingerprints
- ✅ Applied feature engineering and cleaning

## When to Use This Notebook

Use this workflow when:
1. You have **separate train and test CSV files**
2. Your target is a **categorical variable** (binary or multiclass)
3. You want to **train classification models** (XGBoost, RF, etc.)
4. You need **comprehensive evaluation metrics** and visualizations
5. You want to **save trained models** for deployment

## Workflow Structure

### 12 Major Sections

1. **Environment Setup** - Import libraries and configure settings
2. **Load Datasets** - Load pre-split train and test CSVs
3. **Prepare Features** - Separate features from metadata/target
4. **Class Distribution Analysis** - Check class balance and distribution
5. **Train Model** - Train with hyperparameter tuning option
6. **Model Evaluation** - Comprehensive metrics on train and test sets
7. **Confusion Matrix** - Visualize prediction errors
8. **Classification Report** - Per-class precision, recall, F1
9. **ROC/PR Curves** - Binary classification performance curves
10. **Feature Importance** - Identify most important descriptors
11. **Cross-Validation** - Assess model stability (5-fold CV)
12. **Save Outputs** - Export model, metrics, and predictions

## Key Features

### 🎯 Classification Models Supported
- **XGBoost** (default, gradient boosting)
- **Random Forest** (ensemble of decision trees)
- **LightGBM** (efficient gradient boosting)
- **Logistic Regression** (linear baseline)
- **SVC** (Support Vector Classifier)

### 📊 Evaluation Metrics
- Accuracy and Balanced Accuracy
- Precision, Recall, F1-Score
- Matthews Correlation Coefficient (MCC)
- Cohen's Kappa
- ROC-AUC (binary only)
- Average Precision (binary only)
- Per-class metrics

### 📈 Visualizations
- Class distribution (train vs test)
- Confusion matrix heatmap
- ROC curve with AUC
- Precision-Recall curve
- Feature importance bar chart
- Cross-validation box plots

### 🔍 Analysis Tools
- Class imbalance detection
- Overfitting detection
- Feature importance ranking
- Model stability assessment via CV
- Threshold optimization guidance (binary)

## Prerequisites

### Required Files

```
datasets/
└── [your_dataset]/
    ├── train_clean.csv  # Training set
    └── test_clean.csv   # Test set
```

Each CSV must contain:
- `SMILES_clean` column (or similar) - molecular structures
- `[target_col]` - classification target (labels)
- Feature columns - molecular descriptors (MorganFP_*, RDKitDesc_*, etc.)
- Optional: `Scaffold` column for metadata

### Dependencies

See `requirements.txt`:
- numpy, pandas, scipy
- scikit-learn
- xgboost, lightgbm
- matplotlib, seaborn
- pharmatoxai (local package)

## Quick Start

### 1. Configure Dataset Paths

Edit the first code cell in section 1:

```python
# Specify dataset paths
train_file = '../datasets/PKPD/Clrenal_class_train_clean.csv'
test_file = '../datasets/PKPD/Clrenal_class_test_clean.csv'

# Define column structure
target_col = 'Clrenal_class'  # Your classification target
smiles_col = 'SMILES_clean'   # SMILES column
scaffold_col = 'Scaffold'      # Optional metadata
```

### 2. Choose Model Type

Edit section 4:

```python
model_type = 'xgboost'  # Options: 'xgboost', 'random_forest', 'lgbm', 'logistic', 'svc'
tune_hyperparameters = True  # Enable GridSearchCV
```

### 3. Run All Cells

Execute cells sequentially (or "Run All"):
- Training will take 1-10 minutes depending on dataset size
- GridSearchCV adds ~5-10x to training time
- Progress messages will appear during execution

### 4. Review Results

Check:
- Test accuracy and other metrics (section 5)
- Confusion matrix for error patterns (section 6)
- Feature importance (section 9)
- Cross-validation stability (section 10)

### 5. Save Outputs

Section 11 automatically saves:
- `[experiment]_model.pkl` - Trained model
- `[experiment]_metrics.json` - All metrics
- `[experiment]_predictions.csv` - Test predictions

## Example Dataset

The notebook uses by default:
- **Dataset**: Renal clearance classification
- **Location**: `datasets/PKPD/Clrenal_class_{train|test}_clean.csv`
- **Task**: Binary classification (High/Low clearance)
- **Samples**: ~346 train, ~88 test
- **Features**: ~500 molecular descriptors

To use your own dataset, simply change the paths in section 1.

## Customization Options

### Enable Hyperparameter Tuning

```python
model = train_classification_model(
    X_train, y_train,
    model_type='xgboost',
    tune=True,  # Enable GridSearchCV
    random_state=42
)
```

### Try Different Models

```python
# Compare multiple models
for model_type in ['xgboost', 'random_forest', 'logistic']:
    model = train_classification_model(X_train, y_train, model_type=model_type)
    metrics = evaluate_classification_model(model, X_test, y_test)
    print(f"{model_type}: Accuracy = {metrics['Accuracy']:.3f}")
```

### Adjust Cross-Validation

```python
cv_results = cross_validate_classification(
    X_train, y_train,
    model_type=model_type,
    cv_folds=10,  # Increase folds for more robust estimate
    random_state=42
)
```

## Output Files

After running the notebook:

```
models/
├── classification_xgboost_20260107_141530_model.pkl      # Trained model
├── classification_xgboost_20260107_141530_metrics.json   # All metrics
└── classification_xgboost_20260107_141530_predictions.csv # Test predictions
```

### Load Saved Model

```python
import pickle

# Load model
with open('models/classification_xgboost_20260107_141530_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Make predictions on new data
predictions = model.predict(new_features)
```

## Interpretation Guide

### Accuracy Metrics
- **Accuracy**: Overall correctness (biased if classes imbalanced)
- **Balanced Accuracy**: Average of per-class recall (better for imbalanced data)
- **MCC**: Matthews Correlation Coefficient (-1 to +1, 0 = random)

### For Binary Classification
- **ROC-AUC**: Area under ROC curve (>0.8 = good, >0.9 = excellent)
- **Average Precision**: Summary of Precision-Recall curve
- **F1-Score**: Harmonic mean of precision and recall

### Model Health Checks
- **Overfitting gap > 0.15**: Model memorizing training data
- **Low CV std dev**: Model is stable across folds
- **Imbalance ratio < 0.25**: Consider class weighting or SMOTE

## Troubleshooting

### Class Imbalance Warning

If you see:
```
⚠️  Class imbalance detected! Minority class: 45 (13.0%), Majority class: 301 (87.0%)
```

Solutions:
1. Use `class_weight='balanced'` in model training (edit source code)
2. Apply SMOTE for oversampling minority class
3. Adjust decision threshold (binary classification)
4. Focus on Balanced Accuracy and F1 instead of Accuracy

### Overfitting Detected

If you see:
```
⚠️  Warning: Significant overfitting detected!
```

Solutions:
1. Enable hyperparameter tuning with `tune=True`
2. Try simpler model (e.g., Logistic Regression)
3. Apply feature selection with `run_rfe=True`
4. Collect more training data

### Low Performance

If metrics are poor (<0.7 accuracy):
1. Check class distribution - ensure train/test are similar
2. Try different model types
3. Enable hyperparameter tuning
4. Add more/different molecular descriptors
5. Check for data quality issues

### Memory Errors

If running out of memory:
1. Reduce hyperparameter grid size (edit source code)
2. Use LightGBM instead of XGBoost
3. Reduce number of features via feature selection
4. Process in batches (advanced)

## Best Practices

### ✅ Do This
- Set `random_state=42` for reproducibility
- Check class balance before training
- Use cross-validation to assess stability
- Save model artifacts for deployment
- Compare multiple model types
- Focus on Balanced Accuracy for imbalanced data

### ❌ Avoid This
- Don't use test set for any training decisions
- Don't ignore class imbalance warnings
- Don't rely solely on accuracy for imbalanced problems
- Don't skip cross-validation
- Don't forget to save your trained model

## Next Steps After Training

### 1. Model Improvement
- If performance unsatisfactory, try different models or tuning
- Add more molecular descriptors or different fingerprints
- Apply feature selection to reduce overfitting

### 2. Model Validation
- Apply to external validation set (not train or test)
- Check Applicability Domain on new molecules
- Compare against published benchmarks

### 3. Model Deployment
- Use saved model file for predictions
- Implement in inference pipeline (see `04_Inference_Deployment.ipynb`)
- Document model limitations and valid input range

## Related Notebooks

- **01_EDA_chemicalspace.ipynb** - Exploratory data analysis
- **02_Featurization_Cleaning_Splitting.ipynb** - Feature engineering and splitting
- **03_Training_Evaluation.ipynb** - Regression workflow (similar structure)
- **04_Inference_Deployment.ipynb** - Deploy trained models
- **05_Classification.ipynb** - Alternative classification workflow
- **06_Deep_Learning.ipynb** - Neural network models

## Support and Documentation

- **PharmaToxAI docs**: Check module docstrings in `src/pharmatoxai/`
- **Issues**: Open GitHub issue for bugs or questions
- **Examples**: See `examples/` directory for additional use cases

## Citation

If you use this workflow in your research, please cite PharmaToxAI and relevant publications.

## License

Same as PharmaToxAI project license.

---

**Created**: 2026-01-07  
**Version**: 1.0  
**Author**: PharmaToxAI Development Team
