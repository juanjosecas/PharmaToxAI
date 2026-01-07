# Regression Training and Validation Notebook - Complete Guide

## Overview

The `07_Regression_Training_Validation.ipynb` notebook provides a complete, standalone workflow for training and validating regression models for QSAR/QSPR tasks. It is specifically designed for scenarios where you already have **pre-split Train and Test datasets**.

## Key Features

This notebook is designed to be:
- **Self-contained**: All steps from data loading to model saving
- **Production-ready**: Follows QSAR best practices
- **Well-documented**: Clear explanations and interpretation guides
- **Flexible**: Supports multiple model types and configurations

## Notebook Structure

The notebook contains **8 major sections** organized into clear, logical steps:

### 1. Load Pre-Split Datasets
- Load pre-separated training and test CSV files
- Configure column names (target, SMILES, metadata)
- Display dataset statistics and previews
- Validate data structure

### 2. Prepare Features and Target Variables
- Separate features (X) from target (y)
- Remove metadata columns
- Display feature matrix dimensions
- Show target variable statistics (mean, std, min, max)
- Compare train vs test distributions

### 3. Train Regression Model
- **Supported model types**: 
  - `'xgboost'` - Gradient boosting (default, recommended)
  - `'random_forest'` - Random forest ensemble
  - `'lasso'` - L1 regularized linear model
  - `'ridge'` - L2 regularized linear model
  - `'svr'` - Support vector regression
  - `'lgbm'` - LightGBM gradient boosting
- **Options**:
  - Target transformation (yeojohnson, log1p, sqrt, etc.)
  - Recursive feature elimination (RFE)
  - Hyperparameter tuning via grid search
- Model inspection and attribute display

### 4. Model Evaluation on Test Set
- **Comprehensive metrics**:
  - R² (coefficient of determination)
  - RMSE (root mean squared error)
  - MAE (mean absolute error)
  - MAPE (mean absolute percentage error, if applicable)
- Train vs test comparison
- Overfitting detection with automatic warnings
- Residual analysis

### 5. Visualization
Three critical plots for model assessment:
- **Predicted vs Actual**: Shows how well predictions match reality
- **Residuals Plot**: Detects bias, heteroscedasticity, and patterns
- **Residuals Distribution**: Checks for normality assumption

Each plot includes:
- Both train and test data for comparison
- Interpretation guidelines
- Warning signs to watch for

### 6. Cross-Validation Analysis
- 5-fold cross-validation on training data only
- Plots showing:
  - R² scores across folds
  - RMSE scores across folds
- Stability assessment with automatic interpretation
- Q² (cross-validated R²) calculation

### 7. Save Trained Model
- Save model as pickle file with timestamp
- Generate JSON metadata file including:
  - Model type and parameters
  - Performance metrics
  - Feature names
  - Training/test set sizes
  - Training date
- Ready for deployment

### 8. Summary and Next Steps
- Performance interpretation guidelines
- Recommendations based on results
- Production deployment checklist
- Additional analyses suggestions

## Quick Start

### Prerequisites

1. **Data Requirements**:
   - Pre-split Train and Test CSV files
   - Features already generated (fingerprints or descriptors)
   - Numeric target variable for regression

2. **Python Dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   pip install xgboost lightgbm  # for tree-based models
   ```

3. **PharmaToxAI Installation**:
   ```bash
   pip install -e .  # from repository root
   ```

### Usage Example

```python
# 1. Update file paths in Section 1
train_file = '../datasets/your_dataset/train_clean.csv'
test_file = '../datasets/your_dataset/test_clean.csv'

# 2. Configure column names
target_col = 'your_target_column'  # e.g., 'logP', 'IC50', 'Kp'
smiles_col = 'SMILES_clean'

# 3. Run notebook cells sequentially
# The notebook will guide you through:
#   - Data loading and validation
#   - Model training
#   - Comprehensive evaluation
#   - Visualization and interpretation
#   - Model saving
```

## Performance Interpretation

### R² Score Guidelines

| R² Range | Interpretation | Action |
|----------|----------------|--------|
| > 0.7 | Excellent | Ready for deployment |
| 0.5 - 0.7 | Good | Consider minor improvements |
| 0.3 - 0.5 | Moderate | Needs improvement |
| < 0.3 | Poor | Significant changes needed |

### RMSE Interpretation

- **Context-dependent**: Compare to target variable's standard deviation
- **Rule of thumb**: RMSE should be < 0.5 × std(target) for good models
- **Lower is better**: But watch for overfitting if train RMSE << test RMSE

### Overfitting Indicators

The notebook automatically checks for:
- **R² gap** (train - test) > 0.2: Significant overfitting
- **R² gap** (train - test) > 0.1: Mild overfitting
- **RMSE ratio** (test/train) > 1.5: Model doesn't generalize well

## Customization Options

### 1. Change Model Type

```python
model_type = 'random_forest'  # Try different algorithms
# Options: 'xgboost', 'random_forest', 'lasso', 'ridge', 'svr', 'lgbm'
```

### 2. Enable Hyperparameter Tuning

```python
model = train_regression_model(
    X_train, y_train,
    model_type=model_type,
    tune=True,  # Enables grid search (slower but better performance)
    random_state=42
)
```

### 3. Try Different Target Transformations

```python
model = train_regression_model(
    X_train, y_train,
    model_type=model_type,
    transform_target=True,
    transform_method='log1p',  # Options: 'yeojohnson', 'log1p', 'sqrt', 'quantile_uniform'
    random_state=42
)
```

### 4. Enable Feature Selection

```python
model = train_regression_model(
    X_train, y_train,
    model_type=model_type,
    run_rfe=True,  # Recursive Feature Elimination (slow but may improve performance)
    random_state=42
)
```

### 5. Adjust Cross-Validation

```python
cv_results = cross_validate_model(
    model=model,
    X=X_train,
    y=y_train,
    cv=10  # Increase number of folds for more robust estimate
)
```

## Output Files

Running the notebook generates:

1. **Model File**: `saved_models/{model_type}_regression_model_{timestamp}.pkl`
   - Trained model object ready for predictions
   - Can be loaded with `joblib.load()`

2. **Metadata File**: `saved_models/{model_type}_metadata_{timestamp}.json`
   - Complete model information
   - Performance metrics
   - Feature names and count
   - Training parameters and date

## Best Practices Implemented

✅ **Fixed random seeds** for reproducibility  
✅ **Proper train/test separation** (no data leakage)  
✅ **Multiple evaluation metrics** (not just R²)  
✅ **Comprehensive visualizations** for model diagnostics  
✅ **Cross-validation** for stability assessment  
✅ **Overfitting detection** with automatic warnings  
✅ **Clear documentation** and interpretation guides  
✅ **Metadata tracking** for production deployment  

## Comparison: Regression vs Classification Notebooks

| Feature | Regression (07) | Classification (05) |
|---------|-----------------|---------------------|
| Primary metric | R², RMSE | Accuracy, F1 |
| Visualization | Predicted vs Actual, Residuals | Confusion Matrix, ROC |
| Special analysis | Residual normality | Threshold optimization |
| Target type | Continuous | Categorical |
| Model types | XGBoost, RF, Ridge, SVR, LGBM | XGBoost, RF, SVC, Logistic, LGBM |

## Common Issues and Solutions

### Issue 1: Poor R² Score (< 0.3)

**Possible causes**:
- Insufficient or low-quality features
- High noise in target variable
- Wrong model type for the problem
- Need for target transformation

**Solutions**:
1. Try different model types (especially XGBoost or Random Forest)
2. Enable target transformation: `transform_target=True`
3. Check data quality (outliers, errors)
4. Generate more informative features
5. Collect more training data

### Issue 2: High Overfitting (R² gap > 0.2)

**Solutions**:
1. Enable hyperparameter tuning: `tune=True`
2. Reduce model complexity (e.g., max_depth for trees)
3. Increase regularization (for linear models)
4. Get more training data
5. Remove redundant or noisy features

### Issue 3: Patterns in Residuals Plot

**If you see**:
- **Funnel shape**: Heteroscedasticity - try target transformation
- **Curved pattern**: Non-linear relationships - use tree-based models
- **Outliers**: Check data quality, consider robust models

### Issue 4: High Cross-Validation Variance

**If CV std > 0.1**:
- Model is unstable
- May need more training data
- Try simpler model or more regularization
- Check for extreme outliers in data

## Additional Analyses to Consider

The notebook provides a solid foundation. For advanced work, consider adding:

1. **Feature Importance Analysis**
   - Identify most influential descriptors
   - Guide future feature engineering

2. **Applicability Domain**
   - Define where the model is reliable
   - Flag predictions outside training space

3. **Y-Randomization Test**
   - Validate model isn't learning by chance
   - QSAR model validation requirement

4. **External Validation**
   - Test on completely independent dataset
   - Ultimate test of model quality

5. **SHAP Values**
   - Explain individual predictions
   - Understand feature contributions

## Workflow Integration

This notebook fits into the complete PharmaToxAI workflow:

```
01_EDA_chemicalspace.ipynb          → Explore data
02_Featurization_Cleaning_Splitting.ipynb → Prepare data
↓
07_Regression_Training_Validation.ipynb   ← YOU ARE HERE (if pre-split)
or
03_Training_Evaluation.ipynb             ← Alternative (if need splitting)
↓
04_Inference_Deployment.ipynb        → Deploy model
```

## When to Use This Notebook

**Use this notebook when**:
- ✅ You have pre-split Train and Test datasets
- ✅ You want a complete, standalone regression workflow
- ✅ You need production-ready model training
- ✅ You want comprehensive evaluation and diagnostics

**Use 03_Training_Evaluation.ipynb instead when**:
- You need to perform train/test splitting
- You want to compare multiple splitting strategies
- You need scaffold-based splitting

## Support and Troubleshooting

1. **Check inline documentation**: Each cell has detailed comments
2. **Review visualizations**: They provide diagnostic information
3. **Read interpretation guides**: Included after each major analysis
4. **Consult PharmaToxAI docs**: Module documentation for advanced usage
5. **Open GitHub issue**: For bugs or feature requests

## Example Datasets

The notebook works with any regression dataset, but is tested with:
- **Skin permeability** (logKp)
- **Lipophilicity** (logP)
- **Solubility** (logS)
- **Bioactivity** (pIC50)
- **ADME properties** (clearance, half-life, etc.)

## Citation

If you use this notebook in your research, please cite the PharmaToxAI project.

## License

Same as the PharmaToxAI project license.

## Version History

- **v1.0** (2024): Initial release - Complete regression workflow for pre-split datasets

---

**Ready to start?** Open `07_Regression_Training_Validation.ipynb` and follow the cells step-by-step!
