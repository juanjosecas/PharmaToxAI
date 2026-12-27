# Scaffold-aware QSAR (optional local experts)

`pharmatoxai.scaffold_qsar.ScaffoldAwareQSAR` adds a scaffold-specific local
estimator to a conventional QSAR estimator. It does **not** replace the existing
`scaffold_split`, `train_qsar_regression`, model persistence, or inference APIs.

## Definitions and routing

The scaffold is the RDKit Bemis–Murcko framework, retaining ring systems and
linkers. `scaffold_key(smiles)` returns:

- `CYCLIC`: nonempty Bemis–Murcko scaffold.
- `ACYCLIC`: valid molecule with no Bemis–Murcko ring scaffold.
- `INVALID`: invalid or absent SMILES.

An acyclic molecule is **not** assigned to a shared artificial scaffold.
Invalid SMILES should be excluded from featurization/training; at prediction
time they cannot be reliably featurized from SMILES. Acyclic compounds use
the global model. A cyclic compound uses a local model only if its scaffold
was eligible during training **and** its nearest training analogue within
that scaffold exceeds the Morgan radius-2, 2048-bit Tanimoto threshold.
All other compounds fall back to the global model.

The global model is trained on the entire training partition. Each local model
is trained on the corresponding scaffold subset, provided it has at least
`min_local_samples` records. For classification, local classes must match the
global classes. The descriptor columns and order must match at prediction time.

## Example

```python
from sklearn.ensemble import RandomForestRegressor
from pharmatoxai.scaffold_qsar import ScaffoldAwareQSAR

# X_train/X_test: descriptor DataFrames; smiles_train/smiles_test: aligned SMILES.
model = ScaffoldAwareQSAR(
    RandomForestRegressor(n_estimators=300, random_state=42),
    min_local_samples=20,
    similarity_threshold=0.4,
    local_weight=1.0,
)
model.fit(X_train, y_train, smiles_train)
predictions = model.predict_with_routing(X_test, smiles_test)
model.save("models/scaffold_qsar.joblib")
restored = ScaffoldAwareQSAR.load("models/scaffold_qsar.joblib")
```

Executable illustrative script: `scripts/scaffold_qsar_example.py`.
Use an estimator/pipeline whose preprocessing is fitted **only on training
data**. If descriptor selection, scaling or imputation is necessary, put it
inside the estimator pipeline. Keep SMILES separate from numeric descriptors.

## Experimental design and interpretation

1. Deduplicate and standardize structures before splitting, with explicit
   rules for salts, stereochemistry, tautomers and conflicting endpoints.
2. Reserve an untouched test set; train both global and local models only
   within the training partition. Select thresholds, minimum scaffold size,
   model type and blend weight via inner validation only.
3. Report performance by **seen vs unseen scaffolds**, acyclic compounds,
   similarity bins and applicability-domain status. A scaffold-disjoint test
   will usually route unseen scaffolds to the global model; it cannot establish
   an improvement of local experts on previously seen scaffolds.
4. Compare against the same global estimator, not only against a different
   algorithm. Do not interpret a higher random-split score as extrapolation.
5. A scaffold match alone does not establish an applicability domain:
   assess local structural similarity, descriptor coverage and endpoint
   consistency. Similarity threshold 0.4 and minimum 20 are *starting
   parameters*, not validated acceptance criteria.
6. Fixed `local_weight` is optional; no automatic fitting or optimization
   of blending weights is performed. In classification, use calibrated
   probabilities before interpreting blended probabilities quantitatively.

## Regulatory scope

OECD's five QSAR validation principles require: a defined endpoint; an
unambiguous algorithm; a defined applicability domain; appropriate measures
of goodness-of-fit, robustness and predictivity; and, where possible,
mechanistic interpretation. A scaffold-local model is neither automatically
compliant nor prohibited. Document each global/local model, routing rules,
training sets, versions, uncertainty and external performance in a QMRF/QPRF
or equivalent report as appropriate.

ICH M7(R2) concerns assessment of mutagenic impurities. Its complementary
(Q)SAR methodologies are typically expert-rule-based and statistical. Adding
scaffold-local predictions does not replace the two-method assessment,
expert review, or the relevant applicability-domain considerations. Do not
claim ICH M7 compliance merely because this module is used.

References:
- OECD, *Guidance Document on the Validation of (Quantitative) Structure-Activity
  Relationship [(Q)SAR] Models*, ENV/JM/MONO(2007)2.
- OECD, *QSAR Assessment Framework (QAF)*, Series on Testing and Assessment.
- ICH M7(R2), *Assessment and Control of DNA Reactive (Mutagenic) Impurities
  in Pharmaceuticals to Limit Potential Carcinogenic Risk*.
- Bemis GW, Murcko MA (1996), J Med Chem 39:2887–2893,
  DOI: 10.1021/jm9602928.

## Known limits

This module does not perform hyperparameter optimization, benchmarking,
cross-validation, AD calibration or regulatory report generation. It stores
a joblib artifact separately from existing `save_model()` packages;
`inference.predict()` does not automatically route these artifacts.
Use `ScaffoldAwareQSAR.load(...).predict(..., smiles)`. Load joblib files
only from trusted sources.

## Group-aware classical training

The optional `groups` argument to the existing regression and classification
trainers keeps each chemical group together during internal cross-validation.
Use the existing split helper to compute the same grouping for cyclic and
acyclic molecules, and keep group labels separate from numeric features.

```python
from pharmatoxai.splitting import scaffold_group_keys, split_dataset
from pharmatoxai.training import train_qsar_regression, train_qsar_classification

groups = scaffold_group_keys(df, "Scaffold", smiles_col="SMILES_clean")
train_idx, test_idx, _, _ = split_dataset(
    df, target_col="Activity", scaffold_col="Scaffold",
    smiles_col="SMILES_clean", method="scaffold",
)
result = train_qsar_regression(
    X.loc[train_idx], df.loc[train_idx, "Activity"],
    model_type="random_forest", groups=groups.loc[train_idx], cv=3,
    tune=True, random_state=42,
)
```

For classification, `groups` selects StratifiedGroupKFold when `cv` is an
integer. Explicit GroupKFold/StratifiedGroupKFold objects are supported.
The groups must align with X, and cannot contain missing values. Fold indices
are returned in `result["fold_indices"]` and refer to rows after missing-target
(and classification missing-feature) filtering.

Grouped CV currently requires `cv_repeats=1`, no internal early stopping,
and adequate group/class coverage. Binary XGBoost requires
`balance_classes=False` in grouped mode until fold-fitted weights are
implemented. For nested group validation, use `validate_qsar_external_cv`
with the search estimator at the top level. The existing
`cross_validate_model` and `cross_validate_classification_model` also
accept groups for ordinary estimators. The default behavior without groups
is unchanged. This option does not by itself establish predictive validity.
