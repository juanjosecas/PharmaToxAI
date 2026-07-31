# Activity-cliff analysis

`pharmatoxai.activity_cliffs` detects local discontinuities between molecular
structure and experimental activity. It keeps detection separate from model
evaluation: an experimental cliff is defined from measured activity, whereas a
predicted cliff is evaluated later from predicted activities.

## Operational definition

Activities are represented internally as:

```text
pActivity = -log10(Activity [M])
```

The detector supports M, mM, µM (`uM`, `µM`, or `μM`), nM, and pM. Existing
`pActivity`, `pIC50`, `pKi`, and `pEC50` values can be supplied without another
log transform. Concentrations must be finite and positive.

For exact observations, a pair is classified using configurable thresholds:

- cliff: `|Δ pActivity| >= cliff_delta` (default 2.0);
- noncliff: `|Δ pActivity| <= noncliff_delta` (default 1.0);
- intermediate: strictly between both thresholds.

Intermediate pairs are not forced into binary evaluation.

## Experimental context

Pairs are generated only within equal `context_cols`. Suitable columns include
target, assay, organism, cell line, protocol, activity type, and endpoint. Do
not combine Ki, IC50, and EC50 or mix functional, binding, biochemical, and
cellular assays unless they are scientifically comparable.

An empty context list is accepted for small curated datasets. The returned
`parameters["warnings"]` then contains `empty_context_cols`; comparability is
the caller's responsibility.

## Structures, stereochemistry, and replicates

The detector parses SMILES with RDKit and records original, canonical isomeric,
and connectivity-only representations. Identity uses canonical isomeric SMILES,
so enantiomers and E/Z isomers are not collapsed. Connectivity without stereo
is used only to diagnose chirality cliffs.

Replicates are grouped by context and isomeric identity. Their count, median,
range, and conflict flag remain visible. The default conflict threshold is one
log unit. Policies are:

- `median`: retain a median summary and report the conflict;
- `error`: raise on a conflict;
- `reject_conflicts`: place the conflict in `inconsistencies` and exclude it
  from pair generation.

Identical structures are never emitted as an activity-cliff pair.

## Censored activities

Qualifiers `=`, `<`, `<=`, `>`, and `>=` are converted to pActivity intervals.
The inequality reverses when a concentration is transformed with `-log10`.
Limits remain intervals; they are never replaced by exact values.

For two intervals, the detector reports minimum and maximum possible absolute
activity differences. Labels are `confirmed_cliff`, `confirmed_noncliff`,
`intermediate`, or `indeterminate_due_to_censoring`. Binary model evaluation
excludes indeterminate and intermediate pairs by default.

## Pair generation

`pair_mode` can be `mmp`, `similarity`, or `both`.

Similarity mode uses one cached RDKit fingerprint per compound and
`BulkTanimotoSimilarity` within each context. Morgan defaults correspond to
ECFP4 (radius 2, 2048 bits) with chirality enabled. MACCS is also supported.
The exact search remains quadratic. `max_potential_pairs` prevents an accidental
large exhaustive comparison; no dense similarity matrix is materialized.

MMP mode uses RDKit single-cut fragmentation. Only acyclic single bonds are
cut. Variable fragments are limited to 13 heavy atoms, their size difference
to 8 atoms, and the selected core must have at least twice as many heavy atoms
as each variable fragment. The largest valid core is selected with lexical
tie-breaking. Core, fragments, sizes, and directed transformation are retained.

## SALI and SAS

For exact pairs:

```text
SALI = |Δ pActivity| / (1 - Tanimoto)
```

When similarity is numerically one, SALI is undefined and remains `NaN`; the
row is flagged as a fingerprint collision or stereoisomer. Infinity and
dataset-dependent maximum replacement are never used. An optional, separate
`regularized_sali` applies the requested epsilon denominator floor.

The SAS map places similarity on x and activity difference on y. Its four
regions use the configured similarity and cliff thresholds, not a universal
empirical cutoff.

## Structural characterization and generators

Stable categories are chirality, single-site MMP, shared-scaffold R-group,
scaffold change, and unclassified cliffs. Confidence and reason accompany each
classification; ambiguous extended R-group/topology taxonomies are not forced.

Per-compound statistics include eligible neighbors, cliff/noncliff degree,
cliff fraction, activity differences, similarity, unique transformations, and
contexts with cliffs. `is_activity_cliff_generator` uses the configurable
`generator_min_cliffs` threshold, but degree and fraction should always be
interpreted together.

## Split annotation and model evaluation

`annotate_activity_cliff_pair_splits` assigns:

- `Mtrain`: both members in train;
- `Minter`: one member in each split;
- `Mtest`: both members in test;
- `is_mcores`: an Mtest pair whose MMP core was absent from Mtrain and Minter.

Train and test identifiers must be disjoint and cover every pair member.

`activity_cliff_split_diagnostics` reports cliff prevalence, mean test-to-train
nearest-neighbor similarity, unseen scaffold fraction, and unseen MMP-core
fraction. eSIM/eSALI fields are returned as `NaN` with
`extended_similarity_available=False`; this makes the unavailable exact method
explicit instead of silently substituting a different metric.

`evaluate_activity_cliff_predictions` aligns measured and predicted pActivity
by compound identifier. It reports global and cliff-compound MAE/RMSE, pair
delta errors, MCC, precision, sensitivity, specificity, balanced accuracy,
confusion matrix, coverage, and potency-direction accuracy. The predicted
threshold defaults to 1.5 and does not change experimental cliff labels.

## Plotting

Reusable functions in `visualization.py` provide SAS maps, delta distributions,
generator rankings, molecular pair grids, SALI heatmaps, model-performance
comparisons, and split diagnostics. They return `Figure` and `Axes`, do not call
`plt.show()`, and keep scientific calculation outside plotting code. SALI
heatmaps enforce `max_compounds` because they require a dense display matrix.

## Example

```python
from pharmatoxai.activity_cliffs import detect_activity_cliffs
from pharmatoxai.evaluation import evaluate_activity_cliff_predictions
from pharmatoxai.visualization import plot_sas_map

result = detect_activity_cliffs(
    df,
    smiles_col="smiles",
    compound_id_col="compound_id",
    activity_col="activity_nM",
    activity_unit_col="unit",
    context_cols=["assay_id"],
    activity_scale="concentration",
)

figure, axes = plot_sas_map(result["pairs"])

prediction_result = evaluate_activity_cliff_predictions(
    predictions_df,
    result["pairs"],
    predicted_activity_col="predicted_activity",
)
```

See `examples/activity_cliffs_example.py` for a complete offline example.

## Complexity and limitations

- similarity search is exact and quadratic within each context;
- MMP enumeration depends on valid single-cut RDKit fragmentation;
- context compatibility cannot be inferred reliably from free text;
- censored replicate aggregation is conservative but cannot replace a
  statistical assay-specific censoring model;
- experimental uncertainty is reported, not automatically removed;
- activity-aware stress splits are not neutral prospective estimates.

Extended similarity and eSALI are intentionally not implemented. The repository
does not contain an exact reference definition, coincidence threshold, weighting
functions, or published verification values. An approximation is not exposed
under a published method name.

## Methodological references

- Maggiora, G. M. (2006), activity cliffs and molecular similarity.
- Winkler, D. A., and Le, T. C. (2017), activity-cliff concepts and QSAR.
- Dablander et al. (2023), systematic activity-cliff analysis.
- Vivek-Ananth et al. (2023), activity-cliff characterization.
- Hu et al. (2025), ACARL.
- López-Pérez and Miranda-Quintana (2025), extended-similarity activity
  landscape analysis.

These references motivate the methodology; users should consult the original
publications for study-specific definitions and limitations.
