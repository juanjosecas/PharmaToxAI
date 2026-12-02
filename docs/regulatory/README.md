# Regulatory reporting guide

This guide supports evidence preparation, not regulatory certification. Start with the OECD QAF and GD 69; apply endpoint-specific requirements only where relevant. Consult the official source for current version, exact wording and jurisdiction.

## Workflow
1. Define endpoint, context of use, decision and consequences of error before fitting.
2. Record dataset provenance, experimental protocols, units, curation, exclusions and molecule-level split assignments.
3. Record algorithm, features, software versions, seeds, hyperparameters and training procedure.
4. Report independent validation, uncertainty, limitations and applicability domain.
5. Prepare model-level QMRF, prediction-level QPRF and, where combining predictions, QRRF.
6. Record expert review, conflicting evidence and suitability for the intended decision.

See [sources.csv](sources.csv), [crosswalk.csv](crosswalk.csv) and [report templates](templates.md). These are working summaries, not official forms. Section locators are navigation aids; verify exact page and text against the official edition before submission.

## PharmaToxAI evidence
Use curation and splitting artifacts, evaluation metrics, AD artifacts, saved models and metadata. For GNN record graph schema, pooling, architecture and checkpoint; for ACA record thresholds, loss weights, batch strategy and triplet diagnostics. Report latent SHAP separately from chemical interpretation. Compare activity-cliff performance with an otherwise identical baseline. These are scientific recommendations, not mandatory regulatory algorithms.

ICH M7 concerns mutagenic pharmaceutical impurities: two complementary methodologies (expert rule-based and statistical) and expert review where appropriate. Multiple statistical models alone do not establish this complementarity. FDA AI 2025 is a draft; verify its current status. ICH M15 applies in its MIDD context, not automatically to every QSAR. REACH Annex XI is a legal framework distinct from guidance.

Do not mark an item compliant merely because software can generate an artifact. Record actual evidence, reviewer and unresolved gaps. No source PDFs are redistributed here.
