# Multilabel QSAR classification

Predict multiple binary endpoints for the same compound. Each row is a molecule,
each target column is an independent 0/1 label; combinations of positive labels
are allowed. This is **not** multiclass classification.

## Python API

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from pharmatoxai.multilabel import train_qsar_multilabel, evaluate_multilabel_model

df = pd.read_csv("features.csv")
targets = ["Ames", "DILI", "hERG"]
X = df.select_dtypes("number").drop(columns=targets)
y = df[targets].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
result = train_qsar_multilabel(
    X_train, y_train, model_type="random_forest", cv=5, n_jobs=1
)
print(result["cv_summary"])
holdout = evaluate_multilabel_model(result["model"], X_test, y_test)
print(holdout["metrics"])
print(holdout["per_label"])
probabilities = holdout["probabilities"]
```

Models are drawn from the existing `_make_classifier` factory
(`random_forest`, `extra_trees`, `logistic`, `xgboost`, `lgbm`,
etc., subject to installed optional dependencies). `OneVsRestClassifier`
fits a separate binary estimator per endpoint. Feature preprocessing
(imputation, variance filtering, and scaling when applicable) is nested in
the sklearn pipeline and refitted inside every CV fold. Hyperparameter
search is optional (`tune=True`, n_iter random configurations (default 20) from the existing
classification grid; selection default is micro-F1).

Input constraints: at least two named target columns; complete 0/1 labels;
each training target must contain positives and negatives, with at least
`cv` examples of each. Missing feature values are handled through
`impute_nan="median"` (default) or `"mean"`. Missing target labels
are **not** imputed or silently treated as negatives.

## CLI

```bash
python scripts/cli_train.py \
  --input data/features.csv \
  --task multilabel_classification \
  --target-cols Ames DILI hERG \
  --model-type random_forest \
  --cv 5 \
  --output-dir models/multilabel_run
```

CLI outputs `trained_model.joblib` (full fitted sklearn pipeline),
`metrics.json` (untouched random holdout), `metrics_per_label.csv`,
`predictions.csv`, `probabilities.csv`, `cv_summary.csv`, and
`metadata.json`. Load with `joblib.load(...)` in a trusted environment.
`model.target_columns_` records the expected label order. Feature order
is inherited from the fitted pipeline. The CLI's random split is a convenience,
not a chemically independent test split.

## Evaluation

- **subset_accuracy**: all endpoint predictions for a compound must match.
- **hamming_loss**: fraction of individual endpoint predictions that are wrong (lower is better).
- **precision/recall/F1 micro**: pooled predictions across all endpoints; common labels have more influence.
- **precision/recall/F1 macro**: equal contribution per endpoint.
- **F1 and Jaccard samples**: sample-wise label-set agreement.
- **ROC-AUC and average precision**: calculated independently for each endpoint from probabilities, and macro-averaged over defined endpoints.
- **average_precision_micro**: pooled label/compound pairs.

Undefined ROC-AUC (a test label has only one class) and undefined average
precision (no positives) are reported as `NaN`, then omitted from their
macro means. Those per-label results should be inspected explicitly;
a high aggregate score does not imply reliable rare-endpoint performance.
Hard predictions use a fixed threshold of 0.5 by default; change the
threshold only using a validation set, never the test set.

`result["performance"]` measures **training resubstitution** and is
optimistic. Use the cross-validation scores to compare configurations
and the untouched holdout for final evaluation. For molecular QSAR,
prefer a scaffold or externally curated split where possible; the
default random split does not control chemical-series leakage.
This implementation does not support partial labels, multilabel SMOTE,
endpoint-specific probability calibration, or label-dependency modeling.

## Scaffold-aware validation

The CLI accepts a precomputed Bemis–Murcko scaffold column, uses the
existing `scaffold_split` for the external holdout and `GroupKFold` over
the training scaffolds. Identical scaffolds cannot occur in both partitions.
All compounds require a nonmissing scaffold identifier.

```bash
python scripts/cli_train.py \
  --input data/features.csv \
  --task multilabel_classification \
  --target-cols Ames DILI hERG \
  --scaffold-col Scaffold_Bemis_Murcko \
  --model-type logistic --cv 3 \
  --output-dir models/multilabel_scaffold
```

From Python, pass an aligned `groups` vector to
`train_qsar_multilabel(X_train, y_train, groups=scaffolds_train)`.
If any group-aware training fold lacks a positive or negative class for
an endpoint, the function fails with an explicit error: reduce folds or
revise the grouping. GroupKFold does not attempt multilabel stratification;
endpoint prevalence may differ across folds.

## Endpoint thresholds

Probabilities may require different decision thresholds for endpoints
with different prevalences. Keep a separate **validation** partition,
distinct from both the training data used to fit the classifier and the
final test set:

```python
from pharmatoxai.multilabel import (
    optimize_multilabel_thresholds,
    evaluate_multilabel_model,
)

thresholds = optimize_multilabel_thresholds(
    model, X_val, y_val, metric="f1"
)
test_result = evaluate_multilabel_model(
    model, X_test, y_test, threshold=thresholds.to_numpy()
)
```

The optimizer uses a fixed grid of 0.05–0.95 in increments of 0.05 by
default, independently for each endpoint. It supports F1 or balanced
accuracy, and refuses validation endpoints with only one observed class.
Threshold selection on test data invalidates holdout inference.

The per-label table additionally reports specificity, balanced accuracy,
Matthews correlation coefficient (MCC), prevalence and Brier score.
Balanced accuracy and ROC-AUC are undefined if the holdout contains a
single class. Brier measures probabilistic error, but does not alone prove
calibration; thresholds do not calibrate probabilities. For heavily
imbalanced labels, average precision should be interpreted against the
endpoint prevalence baseline.
