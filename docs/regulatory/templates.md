# Working report templates

Use the official OECD QAF forms for formal submissions. These abbreviated templates are internal evidence collection aids; blank fields mean missing evidence.

## QMRF — model
- Model identifier/version, developer, date:
- Endpoint, units, experimental protocol, intended use:
- Dataset sources, inclusion/exclusion, curation, sample counts:
- Algorithm, features, hyperparameters, versions, seeds:
- Training/validation/test assignment and independence:
- Fit, robustness, external predictivity and uncertainty:
- AD definition, calibration data, thresholds and limitations:
- Mechanistic interpretation if possible:
- Artifact locations, hashes, reviewer, unresolved issues:

## QPRF — prediction
- Model identifier/version and QMRF reference:
- Substance identity, input structure and preprocessing:
- Predicted endpoint, value, units and uncertainty:
- AD result, nearest analogues and supporting evidence:
- Reliability, limitations and suitability for intended use:
- Expert review, date and decision:

## QRRF — combined result
- Substance, endpoint and context of use:
- Constituent predictions and QPRF references:
- Evidence quality, independence and discordances:
- Integration method and justification:
- Final result, uncertainty, limitations and reviewer:

## MAP / MAR (MIDD context)
- Question, context of use, risk, planned acceptance criteria:
- Planned data, methods, validation and sensitivity analyses:
- Executed analyses, deviations, results and limitations:
- Evidence assessment, decision and review:

## Additional scientific evidence (not universal regulatory requirements)
- Scaffold split and chemical overlap diagnostics.
- Activity cliff definition, pair construction, cliff-specific errors.
- GNN graph schema and architecture; ACA ablation and triplet counts.
- AD coverage and error by domain; uncertainty calibration.
- SHAP reference population and representation; mechanistic evidence separately.
