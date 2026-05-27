# Descriptor Pruning Function

## Overview

The `suggest_descriptor_pruning()` function in [pharmatoxai/evaluation.py](../src/pharmatoxai/evaluation.py) provides an automated way to identify molecular descriptors that can be safely removed from QSAR/QSPR models without significant performance loss.

The function combines **SHAP (SHapley Additive exPlanations)** values and **feature importance** metrics to create a combined score, enabling robust suggestions for descriptor pruning.

## Why Descriptor Pruning?

- **Simpler models**: Fewer descriptors reduce model complexity and increase interpretability
- **Faster inference**: Smaller feature space means faster predictions
- **Reduced noise**: Removing low-impact descriptors can improve generalization
- **Cost savings**: Fewer descriptors needed for new compound screening
- **Better transferability**: Models with fewer features are often more transferable across datasets

## Function Signature

```python
def suggest_descriptor_pruning(
    shap_df: Optional[pd.DataFrame] = None,
    importance_df: Optional[pd.DataFrame] = None,
    shap_weight: float = 0.5,
    importance_weight: float = 0.5,
    threshold: Optional[float] = None,
    method: str = "percentile",
    percentile: float = 25.0,
    verbose: bool = True,
) -> pd.DataFrame:
```

## Quick Start with `reg_shap` Dictionary

If you have a `reg_shap` dictionary from `explain_with_shap()` or `explain_class_shap()`, use the convenience wrapper:

```python
from pharmatoxai.evaluation import suggest_descriptor_pruning_from_shap_dict

# Assuming:
# reg_shap = explain_with_shap(model, X_train, X_test)
# importance_df = importances_from_model(model, features, X_test, y_test)

pruning = suggest_descriptor_pruning_from_shap_dict(
    shap_dict=reg_shap,           # Pass the entire dictionary
    importance_df=importance_df,
    method='percentile',
    percentile=25.0,
)

# Get features to remove
features_to_remove = pruning[pruning['Recommendation'] == 'PRUNE']['Feature'].tolist()
```

Or, if using direct `suggest_descriptor_pruning()`:

```python
pruning = suggest_descriptor_pruning(
    shap_df=reg_shap['feature_importance'],  # Extract DataFrame
    importance_df=importance_df,
    method='percentile',
    percentile=25.0,
)
```

## Required Inputs

At least one of the following must be provided:

1. **`shap_df`**: DataFrame from `explain_with_shap()` or `explain_class_shap()`
   - Columns: `feature` (or `Feature`), `MeanAbsSHAP` (or similar)
   
2. **`importance_df`**: DataFrame from `importances_from_model()`
   - Columns: `Feature`, `Importance`

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `shap_weight` | float | 0.5 | Weight for SHAP metric in combined score (0-1) |
| `importance_weight` | float | 0.5 | Weight for importance metric in combined score (0-1) |
| `method` | str | "percentile" | Threshold method: `"percentile"` or `"absolute"` |
| `percentile` | float | 25.0 | Percentile cutoff (0-100) when method="percentile" |
| `threshold` | float | None | Fixed cutoff value when method="absolute" |
| `verbose` | bool | True | Print summary statistics and recommendations |

## Output

Returns a DataFrame with columns:

| Column | Type | Description |
|--------|------|-------------|
| `Rank` | int | Rank from highest to lowest combined score |
| `Feature` | str | Descriptor name |
| `SHAP_Score` | float | Normalized SHAP importance (0-1), NaN if not provided |
| `Importance_Score` | float | Normalized feature importance (0-1), NaN if not provided |
| `Combined_Score` | float | Weighted combination of both metrics (0-1) |
| `Recommendation` | str | `"KEEP"`, `"PRUNE"`, or `"UNCERTAIN"` |
| `Rationale` | str | Brief explanation of the recommendation |

## Usage Examples

### Example 1: Combine SHAP and Feature Importance

```python
from pharmatoxai.evaluation import (
    explain_with_shap,
    importances_from_model,
    suggest_descriptor_pruning,
)

# Train a regression model (assuming model is already trained)
# ...

# Calculate SHAP values
shap_result = explain_with_shap(
    model, X_train, X_test,
    feature_names=X_train.columns.tolist(),
)
shap_df = shap_result["feature_importance"]

# Calculate feature importance
importance_df = importances_from_model(
    model, 
    X_train.columns.tolist(),
    X_test,
    y_test,
)

# Get pruning suggestions (combine both metrics equally)
pruning_suggestions = suggest_descriptor_pruning(
    shap_df=shap_df,
    importance_df=importance_df,
    shap_weight=0.5,
    importance_weight=0.5,
    method="percentile",
    percentile=25.0,  # Bottom 25% of features
)

# View recommendations
print(pruning_suggestions)

# Get only features recommended for pruning
prune_mask = pruning_suggestions["Recommendation"] == "PRUNE"
features_to_remove = pruning_suggestions.loc[prune_mask, "Feature"].tolist()
print(f"Suggested features to remove: {features_to_remove}")
```

### Example 2: SHAP-Only Pruning

```python
# Use only SHAP values (e.g., if importance is not available)
pruning_suggestions = suggest_descriptor_pruning(
    shap_df=shap_df,
    importance_df=None,
    method="percentile",
    percentile=20.0,  # Remove bottom 20%
    verbose=True,
)
```

### Example 3: Absolute Threshold Pruning

```python
# Use a fixed threshold instead of percentile
pruning_suggestions = suggest_descriptor_pruning(
    shap_df=shap_df,
    importance_df=importance_df,
    method="absolute",
    threshold=0.05,  # Remove features with combined score < 0.05
    verbose=True,
)
```

### Example 4: Emphasize SHAP Over Importance

```python
# If you trust SHAP more than importance, adjust weights
pruning_suggestions = suggest_descriptor_pruning(
    shap_df=shap_df,
    importance_df=importance_df,
    shap_weight=0.7,      # 70% SHAP
    importance_weight=0.3,  # 30% importance
    method="percentile",
    percentile=30.0,
    verbose=True,
)
```

## Normalization Strategy

Both SHAP and importance values are normalized to [0, 1] independently:
- Min value → 0
- Max value → 1
- If all values are identical → 0.5

If a feature is missing one metric (e.g., NaN in SHAP), the other metric is used as-is.

## Threshold Strategies

### Percentile Method
- Default approach
- Removes bottom N% of features by combined score
- Example: `percentile=25` removes features in lowest 25% of scores
- Useful for: "I want to keep top X% of features"

### Absolute Method
- Fixed cutoff value
- Removes features with score < threshold
- Example: `threshold=0.05` removes all features with score < 0.05
- Useful for: "I want to keep only features with impact > X"

## Best Practices

1. **Use both metrics when possible** — Combining SHAP and importance provides more robust recommendations

2. **Start conservative** — Begin with `percentile=20-25%` and validate model performance before removing more features

3. **Validate performance** — Always retrain and validate the model after pruning to ensure performance is acceptable

4. **Check domain knowledge** — Don't remove descriptors without considering their chemical relevance

5. **Progressive pruning** — Remove features iteratively and monitor metrics at each step

## Example Workflow

```python
# Step 1: Train initial model
model = train_model(X_train, y_train)

# Step 2: Get baseline metrics
baseline_metrics = evaluate_model(model, X_test, y_test)
print(f"Baseline R2: {baseline_metrics['R2']:.4f}")

# Step 3: Calculate SHAP and importance
shap_result = explain_with_shap(model, X_train, X_test)
importance_df = importances_from_model(model, X_train.columns, X_test, y_test)

# Step 4: Get pruning suggestions
pruning = suggest_descriptor_pruning(
    shap_df=shap_result["feature_importance"],
    importance_df=importance_df,
    percentile=25.0,
)

# Step 5: Prune features and retrain
features_to_keep = pruning[pruning["Recommendation"] == "KEEP"]["Feature"].tolist()
X_train_pruned = X_train[features_to_keep]
X_test_pruned = X_test[features_to_keep]

model_pruned = train_model(X_train_pruned, y_train)

# Step 6: Compare metrics
pruned_metrics = evaluate_model(model_pruned, X_test_pruned, y_test)
print(f"Pruned R2: {pruned_metrics['R2']:.4f}")
print(f"Features removed: {len(X_train.columns) - len(features_to_keep)}")
print(f"R2 difference: {baseline_metrics['R2'] - pruned_metrics['R2']:.4f}")
```

## Notes

- The function **does not modify any data** — it only provides recommendations
- Features are recommended based purely on statistical importance, not domain knowledge
- Always validate recommendations with domain experts before removing descriptors
- The function handles missing values gracefully using NaN
- Normalized scores are always in [0, 1] range for easy interpretation

## References

- SHAP: Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. https://arxiv.org/abs/1705.07874
- Feature Importance: Gini/permutation importance from sklearn
