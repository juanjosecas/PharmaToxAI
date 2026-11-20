# PharmaToxAI Documentation

This directory contains the current user-facing documentation for PharmaToxAI.

## Quick Links

- **[ONNX Browser Demo](../demo/)** - Load a PharmaToxAI-exported ONNX model and run inference locally in the browser

- **[API Reference](API_REFERENCE.md)** - Main index of modules, functions, and short usage examples
- **[OECD QSAR Reports](OECD_QSAR_REPORTS.md)** - Regulatory reporting helpers
- **[Read-across](read_across.md)** - Similarity search, CTX/ChEMBL/PubChem helpers, and quantitative read-across
- **[Regression uncertainty](uncertainty.md)** - Split conformal, scaled conformal, interval evaluation, and calibration
- **[Model Persistence](model_persistence.md)** - Native persistence, portable packages, and optional ONNX export

## Module Documentation

### Core Workflow Modules

1. **[Data I/O](data_io.md)** - Loading and saving datasets
2. **[Curation](curation.md)** - SMILES standardization and cleaning
3. **[Featurization](featurization.md)** - Molecular descriptors and fingerprints
4. **[Feature Cleaning](feature_cleaning.md)** - Descriptor preprocessing
5. **[Splitting](splitting.md)** - Random, stratified, scaffold, Kennard-Stone, and Butina splits
6. **[Training](training.md)** - Model training, tuning, CV, regularization, and ensembles
7. **[Multilabel QSAR](multilabel.md)** - Multiple binary endpoints, CV and appropriate metrics
8. **[Evaluation](evaluation.md)** - Regression/classification metrics, explainability, and applicability domain
9. **[Inference](inference.md)** - Predictions from trained and saved models
10. **[Model Persistence](model_persistence.md)** - Saving/loading experiments, portable packages, and ONNX export
11. **[Regression Uncertainty](uncertainty.md)** - Conformal calibration and prediction intervals

### Chemistry, Analysis, and Utilities

11. **[Read-across](read_across.md)** - Remote analogue search and local quantitative read-across
12. **[Activity-cliff analysis](activity_cliffs.md)** - Detect and summarize activity cliffs
13. **[EDA](eda.md)** - Exploratory analysis, PCA/UMAP, scaffolds, and chemical space
14. **[Alerts](alerts.md)** - Chemical alerts and structural flags
15. **[Discretization](discretization.md)** - Continuous-to-categorical endpoints
16. **[QM Featurization](qm_featurization.md)** - xTB-derived quantum-mechanical features
17. **[Molfeat Featurization](molfeat_featurization.md)** - Optional Molfeat-based molecular representations
18. **[pKa](pka.md)** - pKa-related utilities
19. **[Workflows](workflows.md)** - End-to-end integrated workflows

### Additional Guides

- **[Descriptor Pruning](DESCRIPTOR_PRUNING.md)**

## Getting Started

For a compact end-to-end example and a module-level function index, start with the [API Reference](API_REFERENCE.md).

## Scaffold-aware QSAR

See [Scaffold-aware QSAR](scaffold_qsar.md) for local scaffold models, global fallback, handling of acyclic molecules, usage examples and OECD/ICH considerations.
