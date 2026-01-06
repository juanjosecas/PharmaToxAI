# Classification Notebook - Comprehensive Guide

## Overview

The `05_Classification.ipynb` notebook has been comprehensively updated to mirror the structure and depth of the regression notebook (`03_Training_Evaluation.ipynb`) while being specifically adapted for classification tasks.

## What's New

### Enhanced Structure
The notebook now includes 27 cells organized into 9 major sections:

1. **Load and Inspect Cleaned Datasets**
   - Dataset statistics
   - Class distribution visualization
   - Class balance analysis with warnings
   - Feature overview

2. **Train Classification Model**
   - Multiple model support (XGBoost, Random Forest, SVC, Logistic, LightGBM)
   - Hyperparameter tuning option
   - Model pipeline visualization
   - Training time tracking

3. **Model Evaluation**
   - Comprehensive metrics (Accuracy, Precision, Recall, F1, MCC, etc.)
   - Train/test performance comparison
   - Overfitting detection

4. **Detailed Classification Report**
   - Per-class precision, recall, F1-score
   - Support counts
   - Weighted averages

5. **Confusion Matrix**
   - Visual heatmap with annotations
   - Per-class accuracy breakdown
   - Error pattern analysis

6. **ROC and Precision-Recall Curves** (Binary Classification)
   - ROC curve with AUC score
   - PR curve with baseline comparison
   - Performance interpretation

7. **Feature Importance Analysis**
   - Top 25 features visualization
   - Cumulative importance statistics
   - Feature ranking table

8. **Cross-Validation Analysis**
   - 5-fold cross-validation
   - Box plot visualizations
   - Stability assessment

9. **Threshold Optimization** (Binary Classification)
   - Metrics vs threshold curves
   - Optimal threshold identification
   - Threshold selection guidelines

10. **Save Model and Experiment**
    - Model artifact saving
    - Metrics export
    - Predictions export

11. **Summary and Conclusions**
    - Performance summary
    - Next steps recommendations
    - Reproducibility checklist

## Key Features

### Visualizations
- **Class Distribution**: Bar charts with counts and percentages
- **Confusion Matrix**: Annotated heatmap
- **ROC/PR Curves**: Performance curves with AUC scores
- **Feature Importance**: Horizontal bar chart
- **Cross-Validation**: Box plots with individual fold scores
- **Threshold Analysis**: Line plots for multiple metrics

### Analysis Tools
- Class imbalance detection and warnings
- Overfitting gap calculation
- Feature importance ranking
- Model stability assessment
- Threshold optimization

### Professional Touches
- Clear section headers and descriptions
- Interpretation guidelines throughout
- Best practices recommendations
- Actionable next steps
- Reproducibility documentation

## Usage

```python
# Run the notebook cell by cell
# Required data files:
#   - ../datasets/PKPD/Clrenal_class_train_clean.csv
#   - ../datasets/PKPD/Clrenal_class_test_clean.csv

# The notebook will:
# 1. Load and visualize the classification data
# 2. Train a classification model
# 3. Generate comprehensive evaluation metrics
# 4. Create publication-quality visualizations
# 5. Perform cross-validation analysis
# 6. Optimize decision threshold (if binary)
# 7. Save model artifacts for deployment
```

## Comparison with Regression Notebook

| Aspect | Regression | Classification |
|--------|-----------|----------------|
| Total Cells | 16 | 27 |
| Major Sections | 7 | 9 |
| Visualizations | 3 | 7 |
| Metrics | Continuous | Categorical |
| Special Features | Residual analysis | Threshold optimization |

## Dependencies

The notebook requires:
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- xgboost
- lightgbm
- pharmatoxai (local package)

## Customization

### Change Model Type
```python
model_type = 'xgboost'  # Options: 'xgboost', 'random_forest', 'svc', 'logistic', 'lgbm'
```

### Enable Hyperparameter Tuning
```python
model = train_classification_model(
    X_train, y_train,
    model_type=model_type,
    tune=True,  # Enable grid search
    random_state=42
)
```

### Adjust Cross-Validation
```python
cv_results = cross_validate_classification(
    X_train, y_train,
    model_type=model_type,
    cv_folds=10,  # Increase folds
    random_state=42
)
```

## Output Files

When you run the notebook, it generates:
- `../models/{experiment_name}_model.pkl`: Trained model
- `../models/{experiment_name}_metrics.json`: Performance metrics
- `../models/{experiment_name}_predictions.csv`: Test predictions

## Best Practices Included

1. **Fixed Random Seeds**: Ensures reproducibility
2. **Train/Test Split**: Proper held-out validation
3. **Class Balance Check**: Warns about imbalanced data
4. **Multiple Metrics**: Not just accuracy
5. **Cross-Validation**: Assesses model stability
6. **Visualization**: Clear, interpretable plots
7. **Documentation**: Comprehensive explanations

## Future Enhancements

Potential additions (not yet implemented):
- SHAP values for feature explanation
- Learning curves for sample size analysis
- Calibration plots for probability assessment
- Multi-class ROC curves (one-vs-rest)
- Feature selection experiments
- Model comparison framework

## Support

For issues or questions:
1. Check the inline documentation in the notebook
2. Review the PharmaToxAI module documentation
3. Refer to the regression notebook for similar patterns
4. Open an issue on the GitHub repository

## Authors

Created as part of the PharmaToxAI framework for QSAR/QSPR/ADMET modeling.

## License

Same as the PharmaToxAI project license.
