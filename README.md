# PharmaToxAI

PharmaToxAI is a modular QSAR, QSPR, ADMET, and chemical-toxicity modeling toolkit for drug discovery and molecular safety workflows.

It provides practical utilities for dataset ingestion, chemical curation, molecular featurization, applicability-domain analysis, model training, model persistence, inference, reporting, and exploratory cheminformatics.

## Overview

PharmaToxAI helps researchers and model developers:

- Load datasets from CSV, TSV, Parquet, Excel, Pickle, and HDF5 files.
- Download or assemble public datasets from PubChem, ChEMBL, ZINC, and EPA DSSTox sources.
- Curate SMILES with RDKit-based validation, standardization, salt handling, tautomer handling, deduplication, and mixture checks.
- Generate RDKit descriptors, custom derived descriptors, fingerprints, Mordred descriptors, PaDEL descriptors, and xTB-based quantum features.
- Detect structural alerts, drug-likeness violations, charge alerts, reactive groups, covalent warheads, and selected nitrosamine patterns.
- Clean descriptor matrices with missing-value filtering, variance filtering, correlation filtering, VIF analysis, distribution-shift checks, and outlier handling.
- Split datasets with random, stratified, scaffold, scaffold-stratified, Kennard-Stone, and Butina clustering strategies.
- Train regression, classification, ensemble, submodel, and neural-network models.
- Evaluate predictions with regression metrics, classification metrics, uncertainty estimates, and applicability-domain flags.
- Save model packages with metadata and reload them for reproducible inference.
- Generate QMRF-style reports and supporting model documentation.

## Main Modules

### Data And Database Access

- `data_io`: robust file loading and saving for tabular datasets.
- `database_download`: helpers for PubChem properties and bioassays, ChEMBL assay/activity workflows, ZINC subsets, and EPA DSSTox records.

### Chemical Curation

- `curation`: SMILES standardization, validation, InChIKey generation, deduplication, stereocenter counts, mixture detection, and outlier filtering.
- `physchem_utils`: physical constants, unit conversion, IC50/pIC50 conversion, concentration conversion, dilution calculations, periodic-table helpers, and simple physicochemical equations.

### Molecular Features

- `featurization`: RDKit descriptors, custom derived descriptors, Mordred descriptors, PaDEL descriptors, Morgan fingerprints, MACCS keys, Tanimoto statistics, and fingerprint-density summaries.
- `qm_featurization`: xTB-oriented quantum-mechanical feature generation, RDKit 3D geometry preparation, xTB execution helpers, WBO/ESP/Fukui parsing, atom-level tables, rich feature exports, and atom property maps.
- `alerts`: Lipinski, Veber, Egan, Ghose, charge, size, SMARTS, structural-core, reactive-group, and covalent-warhead alerts.
- `nitrosamine`: nitrosamine pattern detection, feature extraction, scoring, drawing, and batch analysis.

### Dataset Preparation

- `feature_cleaning`: descriptor matrix cleaning, imputation, low-variance filtering, correlation filtering, VIF cleanup, low-cardinality filtering, distribution-shift checks, low-signal filtering, PCA cleanup, and leverage outlier detection.
- `discretization`: binary, multiclass, and quantile-based endpoint discretization.
- `splitting`: random, stratified, scaffold, generic scaffold, scaffold-stratified, Kennard-Stone, Butina clustering, and task-aware dataset split helpers.
- `augmentation`: SMILES randomization, descriptor noise, SMOGN regression augmentation, GMM sampling, and augmentation experiment utilities.

### Modeling

- `training`: QSAR/QSPR regression and classification training, cross-validation, model selection, GPU detection, experiment save/load helpers, and ensemble prediction intervals.
- `nn_models`: PyTorch MLP regressor and classifier architectures.
- `nn_training`: PyTorch training, dataloaders, prediction, and classification probability helpers.
- `submodeling`: cluster-specific models, residual models, mixture-of-experts utilities, and SHAP summaries by submodel.
- `workflows`: high-level workflows for rapid QSAR model development and model comparison plots.

### Evaluation, Inference, And Reporting

- `evaluation`: regression metrics, classification metrics, calibration, ROC/PR curves, threshold analysis, applicability-domain projection, Hotelling T2, robust Mahalanobis distance, k-NN distance, and prediction intervals.
- `model_persistence`: save/load model packages, pipelines, metadata, saved-model listings, deletion, and summary export.
- `inference`: single and batch prediction, saved-model prediction, ensemble prediction, uncertainty estimates, feature validation, model-info inspection, and Tanimoto search.
- `generate_qmrf`: QMRF metadata assembly, dataset/model/descriptor summaries, AD summaries, SHAP summaries, and Word/TXT report generation.
- `eda`: dataset inspection, target summaries, correlation analysis, PCA, t-SNE, UMAP, clustering, chemical-space plots, molecule rendering, scaffold analysis, structural outlier detection, target transformations, and Lipinski profiles.
- `visualization`: 2D/3D molecule rendering, atom/bond coloring, py3Dmol views, SMARTS highlighting, descriptor plots, fingerprint plots, and molecule image overlays for matplotlib.

## Installation

### uv (Linux, Windows and macOS)

Install uv using the official installer: https://docs.astral.sh/uv/getting-started/installation/

On Windows (PowerShell), install Git and uv:

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

On macOS, with Homebrew:

```bash
brew install git uv
```

On Linux, install Git using your distribution package manager and uv using the official installer.

Restart the terminal after installation if needed. The following commands work on all three platforms:

```bash
git clone https://github.com/juanjosecas/PharmaToxAI.git
cd PharmaToxAI
uv python install 3.11
uv sync --python 3.11
uv run python -c "import pharmatoxai; from rdkit import Chem; print(Chem.MolFromSmiles('CCO') is not None)"
uv pip check
```

uv sync installs the local project in editable mode by default. For optional features:

```bash
uv sync --extra notebooks --extra pyg
uv sync --extra deepchem
```

Specify all desired extras in each sync command. To install without cloning, in a separate directory:

```bash
uv venv --python 3.11
uv pip install "git+https://github.com/juanjosecas/PharmaToxAI.git"
```

The first project sync resolves dependencies and generates uv.lock if absent. Once a lockfile is generated and validated, use uv sync --locked to reproduce it. Cross-platform resolution and all extras are not yet certified.

Windows: use 64-bit Python and PowerShell; Java is required for PaDEL and xTB requires a compatible executable on PATH. WSL2 is an alternative for Linux-oriented external tools.

macOS: use native ARM64 Python on Apple Silicon and x86_64 Python on Intel. Avoid mixing architectures. CUDA is not available on macOS; PyTorch MPS availability and PharmaToxAI backend support must be checked separately. Java and xTB must match the host architecture. Homebrew can supply Java and libomp when needed.

On Linux and Windows, NVIDIA GPU use requires compatible drivers and PyTorch CUDA builds; uv alone does not guarantee GPU compatibility. The default installation does not certify CUDA, Java or xTB functionality.

### Standard Install

```bash
git clone https://github.com/juanjosecas/PharmaToxAI.git
cd PharmaToxAI
pip install -r requirements.txt
pip install .
```

### Developer Mode

Use editable install mode when you are modifying the source code:

```bash
git clone https://github.com/juanjosecas/PharmaToxAI.git
cd PharmaToxAI
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

After this, imports use the local `src/pharmatoxai` code directly, so source edits are visible without reinstalling.

### Conda Environments

CPU-oriented environment:

```bash
conda env create -f environment.yml
conda activate pharmatoxai
python -m pip install -e .
```

GPU-oriented environment:

```bash
conda env create -f environment-gpu.yml
conda activate pharmatoxai-gpu
python -m pip install -e .
```

### Requirements

- Python >= 3.11
- RDKit
- pandas, numpy, scipy, statsmodels, scikit-learn
- XGBoost, LightGBM, CatBoost, imbalanced-learn
- PyTorch for neural-network and selected training utilities
- matplotlib, seaborn, UMAP-learn, SHAP
- py3Dmol for interactive 3D molecule visualization
- MordredCommunity, PaDELPy, PyTDC, chembl_webresource_client
- python-docx for QMRF Word reports
- openpyxl, pyarrow, and tables for Excel, Parquet, and HDF5 IO support

Some quantum workflows also expect an external `xtb` executable on `PATH`.
PaDEL descriptor generation requires Java.

## Quick Start

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import stratified_split
from pharmatoxai.training import train_qsar_regression
from pharmatoxai.evaluation import evaluate_model

df = load_data("your_data.csv")

df["SMILES_clean"] = df["SMILES"].apply(standard_smiles)
df = df.dropna(subset=["SMILES_clean", "Activity"])

df_features = generate_fingerprints_dataframe(
    df,
    smiles_col="SMILES_clean",
    radius=2,
    n_bits=2048,
    type="morgan",
)

feature_cols = [c for c in df_features.columns if c.startswith("MorganFP_")]

train_idx, test_idx, train_df, test_df = stratified_split(
    df_features,
    target_col="Activity",
    test_size=0.2,
    n_bins=10,
)

model = train_qsar_regression(
    train_df[feature_cols],
    train_df["Activity"],
    model_type="xgboost",
)["model"]

metrics = evaluate_model(model, test_df[feature_cols], test_df["Activity"])
print(metrics)
```

## Common Workflows

### Public Dataset Assembly

```python
from pharmatoxai.database_download import build_chembl_pic50_dataset

df = build_chembl_pic50_dataset(
    assay_description_query="DPPH",
    standard_type="IC50",
)
```

### Descriptor Generation

```python
from pharmatoxai.featurization import calculate_features

features = calculate_features(
    df,
    smiles_col="SMILES_clean",
    backend=["rdkit2d", "mordred", "morgan"],
)
```

### Applicability Domain

```python
from pharmatoxai.evaluation import applicability_domain

ad_flags = applicability_domain(X_train, X_test, alpha=0.975, k=5)
test_df = test_df.copy()
test_df["AD_violations"] = ad_flags["AD_violations"].values
test_df["In_AD"] = ad_flags["In_AD"].values
```

### Model Persistence And Inference

```python
from pharmatoxai.model_persistence import save_model
from pharmatoxai.inference import batch_predict

save_model(
    model,
    train_df[feature_cols],
    test_df[feature_cols],
    train_df["Activity"],
    test_df["Activity"],
    output_path="models",
    model_name="my_model",
    feature_names=feature_cols,
)

predictions = batch_predict("models/my_model", [new_features[feature_cols]])
```

### QMRF Report Export

```python
from pharmatoxai.generate_qmrf import build_qmrf_metadata, export_qmrf

metadata = build_qmrf_metadata(
    model_name="Example QSAR model",
    endpoint="Activity",
)

export_qmrf(metadata, path="reports/qmrf_report.json")
```

### xTB Feature Tables

```python
from pharmatoxai.qm_featurization import calculate_xtb_features_dataframe

qm_features = calculate_xtb_features_dataframe(
    df,
    smiles_col="SMILES_clean",
    work_root="xtb_runs",
)
```

## Project Structure

```text
PharmaToxAI/
|-- src/
|   `-- pharmatoxai/
|       |-- alerts.py
|       |-- augmentation.py
|       |-- curation.py
|       |-- data_io.py
|       |-- database_download.py
|       |-- discretization.py
|       |-- eda.py
|       |-- evaluation.py
|       |-- feature_cleaning.py
|       |-- featurization.py
|       |-- generate_qmrf.py
|       |-- inference.py
|       |-- model_persistence.py
|       |-- nitrosamine.py
|       |-- nn_models.py
|       |-- nn_training.py
|       |-- physchem_utils.py
|       |-- qm_featurization.py
|       |-- splitting.py
|       |-- submodeling.py
|       |-- training.py
|       |-- visualization.py
|       `-- workflows.py
|-- docs/
|-- notebooks/
|-- scripts/
|-- requirements.txt
|-- environment.yml
|-- environment-gpu.yml
|-- setup.py
`-- README.md
```

## Best Practices

1. Curate SMILES before descriptor generation.
2. Prefer scaffold-aware splitting when evaluating molecular generalization.
3. Keep train/test cleaning fit on the training set and applied to the test set.
4. Check applicability-domain flags before trusting predictions on new molecules.
5. Save model metadata with feature names, endpoint definition, split strategy, and package versions.
6. Use QMRF reporting helpers when preparing regulatory or reproducibility documentation.
7. Verify external dependencies such as Java, PaDEL, and `xtb` before running descriptor workflows that need them.

## GitHub Pages

The project site provides a browsable documentation index and a browser-only ONNX inference demo.

- Documentation: `/docs/`
- ONNX demo: `/demo/`

The demo can load a `model.onnx` generated with `save_model(..., output_format="onnx")`. Optionally load the accompanying `metadata.json` to recover feature names and the expected feature count.

## Documentation

- [API Reference](docs/API_REFERENCE.md)
- [Documentation Index](docs/README.md)
- [OECD QSAR Reports](docs/OECD_QSAR_REPORTS.md)

Module documentation:

- [data_io](docs/data_io.md)
- [curation](docs/curation.md)
- [featurization](docs/featurization.md)
- [alerts](docs/alerts.md)
- [feature_cleaning](docs/feature_cleaning.md)
- [discretization](docs/discretization.md)
- [splitting](docs/splitting.md)
- [training](docs/training.md)
- [evaluation](docs/evaluation.md)
- [eda](docs/eda.md)
- [inference](docs/inference.md)
- [model_persistence](docs/model_persistence.md)
- [workflows](docs/workflows.md)

## Use of LLMs and AI Assistance

This project was developed with the assistance of large language models (LLMs) for code generation, documentation, and testing. LLMs were used to accelerate development and provide suggestions, but all code was reviewed, edited and validated by human developers to ensure correctness and quality.

## Versioning And Releases

PharmaToxAI uses Semantic Versioning with automated releases managed by Release Please.

Commit or squash-merge titles on `main` should use Conventional Commits:

- `fix: ...` -> patch release, such as `0.3.0 -> 0.3.1`.
- `feat: ...` -> minor release, such as `0.3.0 -> 0.4.0`.
- `feat!: ...`, `fix!: ...`, or `BREAKING CHANGE:` -> major release.

Release Please automatically maintains a release pull request. Merging that
release pull request creates the version tag, GitHub Release and `CHANGELOG.md`,
and synchronizes the package and citation version metadata.

## Citation

Please cite PharmaToxAI using [CITATION.cff](CITATION.cff). The latest tagged
version is 0.3.0; setup.py currently identifies a 0.4.0a1 development build.

Casal, Juan José (2026). *PharmaToxAI: A Modular Framework for QSAR, QSPR,
ADMET, and Toxicity Modeling* [Software].
https://github.com/juanjosecas/PharmaToxAI

No Zenodo DOI has been assigned yet. Academic citation is requested for
recognition; it is not an additional license requirement.

## License

Original PharmaToxAI source code, scripts, and documentation are licensed
under Apache License 2.0 (SPDX: `Apache-2.0`).
Copyright 2025-2026 Juan José Casal. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Bundled third-party components retain their original terms and attributions.
Ketcher 3.12.0 is copyrighted by EPAM Systems and other contributors; see
[third_party/ketcher/](third_party/ketcher/) and accompanying JavaScript notices.

Model binaries and experimental datasets are excluded from the source-code
license unless independently documented and licensed. See
[DATA_PROVENANCE.md](DATA_PROVENANCE.md).

The GPL-3.0 `smogn` library is not installed by default; the augmentation
implementation includes a scikit-learn fallback. Open Babel is not part of
the default Conda environment.

### TDC datasets (deprecated integration)

PyTDC is no longer required. `fetch_tdc_dataset()` is deprecated and directs users to [TDC](https://tdcommons.ai/) or [Harvard Dataverse](https://doi.org/10.7910/DVN/21LKWG). Download the dataset, load it with `data_io`, and use PharmaToxAI's native splitting functions. `list_tdc_datasets()` retains the historical catalog with a deprecation warning.
