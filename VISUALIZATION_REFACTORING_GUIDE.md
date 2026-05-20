# Visualization Refactoring Guide — PharmaToxAI

This guide shows how to replace complex plotting code in existing notebooks with the new automated functions from `pharmatoxai.visualization`.

## 8 Identified Plot Patterns → 6 New Functions

After analyzing 15 notebooks, we identified these recurring patterns:

1. ✅ **Training History** → `plot_training_history()`
2. ✅ **Residuals Analysis** → `plot_residuals_analysis()`
3. ✅ **Model Comparison** → `plot_model_comparison_heatmap()`
4. ✅ **Feature Importance** → `plot_feature_importance()`
5. ✅ **Applicability Domain** → `plot_applicability_domain()`
6. ✅ **Distribution Comparison** → `plot_distribution_comparison()`

---

## Before/After Refactoring Examples

### Pattern 1: Training History (4+ appearances)

**BEFORE** (in 03_DeepLearning notebooks):
```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(training_history['train_loss'], label='Train Loss', linewidth=2, alpha=0.8)
axes[0].plot(training_history['val_loss'], label='Validation Loss', linewidth=2, alpha=0.8)
axes[0].set_ylabel('Loss')
axes[0].set_xlabel('Epoch')
axes[0].legend()

axes[1].plot(training_history['learning_rates'], label='Learning Rate', linewidth=2, color='green')
axes[1].set_ylabel('Learning Rate')
axes[1].legend()

plt.tight_layout()
plt.savefig('training_history.png', dpi=300)
```

**AFTER** (using new function):
```python
from pharmatoxai.visualization import plot_training_history

fig, axes = plot_training_history(
    history=training_history,
    metrics=['loss'],  # or ['loss', 'acc'] for multiple
    figsize=(10, 4),
    save_path='training_history.png'
)
```

**Benefits:**
- ✅ 50% fewer lines of code
- ✅ Consistent styling (uses `PLOT_DEFAULTS`)
- ✅ Automatically handles train/val pairs
- ✅ Integrated saving (dpi=300 by default)

---

### Pattern 2: Residuals Analysis (7+ appearances)

**BEFORE** (in 03_Regression and 03_DL_Regression):
```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Predicted vs Actual
axes[0].scatter(y_train, y_pred_train, alpha=0.5, s=20, label='Train', c='gray')
axes[0].scatter(y_test, y_pred_test, alpha=0.70, s=50, label='Test', c='darkblue', edgecolors='black')
axes[0].plot([y_min, y_max], [y_min, y_max], 'k--', lw=2)
axes[0].set_xlabel('Actual')
axes[0].set_ylabel('Predicted')
axes[0].legend()

# Residuals vs Predicted
axes[1].scatter(y_pred_train, residuals_train, alpha=0.5, s=20, c='gray', label='Train')
axes[1].scatter(y_pred_test, residuals_test, alpha=0.70, s=50, c='darkblue', edgecolors='black', label='Test')
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Residuals')
axes[1].legend()

# Residuals Distribution
axes[2].hist(residuals_test, bins=30, alpha=0.7, color='darkblue', edgecolor='black')
axes[2].axvline(residuals_mean, color='green', linestyle='--', lw=2, label='Mean')
axes[2].axvline(residuals_mean + residuals_std, color='orange', linestyle='--', lw=2, label='+1 Std')
axes[2].axvline(residuals_mean - residuals_std, color='orange', linestyle='--', lw=2)
axes[2].set_xlabel('Residuals')
axes[2].set_ylabel('Frequency')
axes[2].legend()

plt.tight_layout()
```

**AFTER**:
```python
from pharmatoxai.visualization import plot_residuals_analysis

fig, axes = plot_residuals_analysis(
    y_actual_train=y_train,
    y_pred_train=y_pred_train,
    y_actual_test=y_test,
    y_pred_test=y_pred_test,
    figsize=(15, 5),
    save_path='residuals_analysis.png'
)
```

**Benefits:**
- ✅ 70% fewer lines of code
- ✅ Automatic residual calculation
- ✅ Consistent color scheme (gray for train, darkblue for test)
- ✅ Statistical lines (mean, ±1σ) automatic

---

### Pattern 3: Model Comparison Heatmap (5+ appearances)

**BEFORE** (in 03_Regression, 03_Classification):
```python
# Metrics by model
metrics_df = pd.DataFrame({
    'Model': ['XGBoost', 'LightGBM', 'RF'],
    'R2': [0.85, 0.83, 0.78],
    'RMSE': [0.65, 0.71, 0.92],
    'MAE': [0.48, 0.52, 0.68],
})

# Normalize (manually complex logic)
heatmap_data = metrics_df.set_index('Model')[['R2', 'RMSE', 'MAE']]
heatmap_normalized = (heatmap_data - heatmap_data.min()) / (heatmap_data.max() - heatmap_data.min())
# Invert metrics where lower is better
heatmap_normalized[['RMSE', 'MAE']] = 1 - heatmap_normalized[['RMSE', 'MAE']]

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(heatmap_normalized, annot=True, fmt='.2f', cmap='RdYlBu_r',
            cbar_kws={'label': 'Normalized Score'}, ax=ax)
ax.set_title('Model Performance Heatmap (Normalized)')
plt.tight_layout()
```

**AFTER**:
```python
from pharmatoxai.visualization import plot_model_comparison_heatmap

fig, ax = plot_model_comparison_heatmap(
    metrics_df=metrics_df,
    model_col='Model',
    metrics_to_invert=['RMSE', 'MAE'],
    figsize=(10, 5),
    cmap='RdYlBu_r',
    save_path='model_comparison.png'
)
```

**Benefits:**
- ✅ 60% fewer lines of code
- ✅ Automatic normalization and inversion
- ✅ Built-in best-practice colormap (red=good)
- ✅ Cleaner axis labels

---

### Pattern 4: Feature Importance (6+ appearances)

**BEFORE** (in 03_Regression, 03_DL_Regression):
```python
# Top features
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False).head(15)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=importance_df, y='feature', x='importance', palette='viridis', ax=ax)
ax.set_title('Feature Importance (Top 15)')
ax.set_xlabel('Importance')
plt.tight_layout()

# (Cumulative importance is often separate code)
```

**AFTER**:
```python
from pharmatoxai.visualization import plot_feature_importance

# Simple version
fig, ax = plot_feature_importance(
    feature_names=feature_names,
    importances=importances,
    top_n=15,
    palette='viridis'
)

# OR with cumulative analysis
fig, axes = plot_feature_importance(
    feature_names=feature_names,
    importances=importances,
    top_n=15,
    show_cumulative=True,  # Adds Pareto analysis
    palette='viridis'
)
```

**Benefits:**
- ✅ 40-50% fewer lines of code
- ✅ Optional cumulative importance curve
- ✅ 80%/90% threshold markers automatically
- ✅ Consistent color scheme

---

### Pattern 5: Applicability Domain (2 appearances)

**BEFORE** (in 03_DL_Regression, 04_Inference):
```python
fig, ax = plt.subplots(figsize=(10, 6))

inside_ad = test_df['In_AD'] == True
outside_ad = test_df['In_AD'] == False

ax.scatter(leverage[inside_ad], residuals_std[inside_ad],
          c='steelblue', s=50, alpha=0.6, label='Inside AD')
ax.scatter(leverage[outside_ad], residuals_std[outside_ad],
          c='red', s=50, alpha=0.6, label='Outside AD')

ax.axhline(y=3.0, color='orange', linestyle=':', linewidth=1.5, label='±3σ')
ax.axhline(y=-3.0, color='orange', linestyle=':', linewidth=1.5)
ax.axvline(x=leverage_threshold, color='gray', linestyle='--', label=f'h* threshold')

ax.set_xlabel('Leverage (Hat)')
ax.set_ylabel('Standardized Residuals')
ax.set_title('Williams Plot (AD Validation)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
```

**AFTER**:
```python
from pharmatoxai.visualization import plot_applicability_domain

fig, ax = plot_applicability_domain(
    leverage=leverage,
    residuals_std=residuals_std,
    in_ad=test_df['In_AD'].values,
    leverage_threshold=None,  # Auto-calculated as 3*mean
    figsize=(10, 6),
    save_path='williams_plot.png'
)
```

**Benefits:**
- ✅ 50-60% fewer lines
- ✅ Automatic threshold calculation
- ✅ Consistent color scheme (steelblue/red)
- ✅ Proper reference lines and styling

---

### Pattern 6: Distribution Comparison (6+ appearances)

**BEFORE** (in 02_Featurization, EDA notebooks):
```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].hist(data_before, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
axes[0].set_title('Before Cleaning')
axes[0].set_xlabel('Value')
axes[0].set_ylabel('Frequency')

axes[1].hist(data_after, bins=30, alpha=0.7, color='#54A24B', edgecolor='black')
axes[1].set_title('After Cleaning')
axes[1].set_xlabel('Value')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
```

**AFTER**:
```python
from pharmatoxai.visualization import plot_distribution_comparison

fig, axes = plot_distribution_comparison(
    data_before=data_before,
    data_after=data_after,
    title='LogP Distribution - Before/After Cleaning',
    xlabel='LogP',
    ylabel='Frequency',
    bins=30,
    figsize=(10, 4),
    save_path='distribution_comparison.png'
)
```

**Benefits:**
- ✅ 60% fewer lines
- ✅ Consistent color scheme (blue before, green after)
- ✅ Single function call for both panels
- ✅ Parameterized labels

---

## Global Configuration: `PLOT_DEFAULTS`

All functions use `PLOT_DEFAULTS` for consistent styling:

```python
from pharmatoxai.visualization import PLOT_DEFAULTS

# Available categories:
PLOT_DEFAULTS['figsize']    # 'small', 'medium', 'large', 'wide', 'molecules', etc.
PLOT_DEFAULTS['dpi']        # 'display': 100, 'save': 300
PLOT_DEFAULTS['colors']     # 'train', 'test', 'inside_ad', 'outside_ad', 'before', 'after'
PLOT_DEFAULTS['alphas']     # transparency for different elements
PLOT_DEFAULTS['marker_sizes']  # 'train': 20, 'test': 50, etc.
PLOT_DEFAULTS['palettes']   # 'importance', 'heatmap', 'patterns', 'confusion'
```

**No need to modify** — automatically applied to all plots.

---

## Migration Path: How to Update Your Notebooks

### Step 1: Add Import
```python
from pharmatoxai.visualization import (
    plot_training_history,
    plot_residuals_analysis,
    plot_model_comparison_heatmap,
    plot_feature_importance,
    plot_applicability_domain,
    plot_distribution_comparison,
)
```

### Step 2: Replace Plot Code
1. Find complex plot blocks (10+ lines)
2. Match the plot type to the table above
3. Replace with the corresponding function call
4. Test that the plot looks the same

### Step 3: Validate Results
The refactored plots should be **visually identical** to the original code:
- Same colors and sizes
- Same axes labels and titles
- Same data representation
- (Just cleaner code!)

---

## Applicable Notebooks for Refactoring

| Notebook | Patterns | Priority |
|----------|----------|----------|
| 03_Regression Training and Validation | All 6 patterns | HIGH |
| 03_Classification Training and Validation | 3, 4, 5 patterns | HIGH |
| 03_DeepLearning Regression | 1, 2, 4, 5 patterns | HIGH |
| 03_DeepLearning Classification | 1, 3, 4 patterns | HIGH |
| 02_Featurization_Cleaning_Splitting | Pattern 6 | MEDIUM |
| 04_Inference_AD_Plots_Structures | Pattern 5 | MEDIUM |
| 01_Exploratory Data Analysis | Pattern 6 | LOW |

---

## Example: Complete Refactoring Session

See the companion notebook `06_Visualization_Automation_Guide.ipynb` for:
- Working examples of each function
- Synthetic data demonstrations
- Before/after comparisons
- Best practices for each plot type

---

## Troubleshooting

### Q: My plot looks different after refactoring!
A: Check:
1. Are parameters (figsize, bins, top_n) the same?
2. Did you use the correct `metrics` or `metric_cols` argument?
3. Are you passing sorted/filtered data in the same way?

### Q: Can I customize further?
A: Yes! All functions accept:
- `figsize`: Override default size
- `save_path`: Save to disk
- `cmap` (for heatmaps): Change colormap
- `palette` (for bars): Change color palette
- `top_n`: Change number of features shown

### Q: What if my plot pattern isn't listed?
A: The original code still works! These functions handle the **80% of repeated code**. For unique plots, keep your custom code.

---

## Data Integrity: No Changes to Original Code

All refactoring:
- ✅ Uses identical calculation logic
- ✅ Preserves SMILES and molecule columns
- ✅ Keeps descriptor calculations deterministic
- ✅ Maintains backward compatibility
- ✅ **Does NOT modify existing functions**

---

**Questions?** Refer to function docstrings:
```python
from pharmatoxai.visualization import plot_residuals_analysis
help(plot_residuals_analysis)
```
