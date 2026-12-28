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

## Using PharmaToxAI in JupyterLab, Jupyter Notebook, scripts and IDEs

PharmaToxAI is a **Python library**, not a separate executable. After installing it, import it from a Python process that uses the **same environment**. The commands below assume you already cloned the repository and installed PharmaToxAI using one of the methods in [Installation](#installation).

**Pick one environment manager** (uv, Conda/Mamba, or venv/pip) for a project. Do not install different versions of RDKit, NumPy or PyTorch in the same environment using multiple managers without checking compatibility.

| Where you want to work | Recommended way to start |
| --- | --- |
| **JupyterLab** | Install the `notebooks` extra, register an `ipykernel` from your environment, select that kernel |
| **Classic Jupyter Notebook** | Start `jupyter notebook` in the environment and select the same kernel |
| **Python script** | `uv run python analysis.py`, `conda run -n pharmatoxai python analysis.py`, or the venv Python |
| **VS Code / Positron** | Select the exact environment interpreter (and matching notebook kernel) |
| **Interactive Python terminal** | Start `uv run python`, `conda run -n pharmatoxai python` or the venv Python |

### 1. JupyterLab with uv (recommended for a repository checkout)

From the root of the PharmaToxAI checkout:

```bash
uv python install 3.11
uv sync --python 3.11 --extra notebooks
uv run python -m ipykernel install --user --name pharmatoxai-uv --display-name "Python (PharmaToxAI · uv)"
uv run jupyter lab
```

Open the URL printed by JupyterLab. In a notebook, choose **Kernel → Change Kernel → Python (PharmaToxAI · uv)**. JupyterLab and the kernel are both installed in the local `.venv/` created by uv; the kernel can also be selected from another Jupyter server on the same computer.

Use `uv sync --python 3.11 --extra notebooks --extra pyg` if you also need the optional PyTorch Geometric integration. Each `uv sync` should include all extras you intend to retain in the synchronized environment.

**Without cloning the source**, create your own project folder and install PharmaToxAI from GitHub into a uv-managed environment:

```bash
mkdir qsar-project
cd qsar-project
uv venv --python 3.11
uv pip install --python .venv/bin/python "pharmatoxai[notebooks] @ git+https://github.com/juanjosecas/PharmaToxAI.git"
uv pip install --python .venv/bin/python jupyterlab ipykernel
.venv/bin/python -m ipykernel install --user --name pharmatoxai-uv --display-name "Python (PharmaToxAI · uv)"
.venv/bin/python -m jupyter lab
```

On Windows PowerShell, replace `.venv/bin/python` with `.venv\Scripts\python.exe`. If a direct Git dependency fails to resolve, use the cloned-checkout procedure above.

### 2. JupyterLab with Conda, Mamba or micromamba

If you cloned the repository and use its CPU environment file:

```bash
# Choose one manager; conda can also manage an environment created by mamba.
mamba env create -f environment.yml
# Or: conda env create -f environment.yml

conda activate pharmatoxai
python -m pip install -e .
python -m pip install ipykernel jupyterlab
python -m ipykernel install --user --name pharmatoxai-conda --display-name "Python (PharmaToxAI · Conda)"
jupyter lab
```

The existing `environment.yml` already installs Jupyter and `ipykernel`; the explicit `jupyterlab` installation ensures the JupyterLab interface is available. For GPU use, use `environment-gpu.yml` and `conda activate pharmatoxai-gpu` instead, and give its kernel a distinct name such as `pharmatoxai-gpu`. Check `torch.cuda.is_available()` before assuming CUDA works.

For a small, manually managed environment instead of the full YAML:

```bash
mamba create -n pharmatoxai python=3.11 -y
conda activate pharmatoxai
python -m pip install -e ".[notebooks]"
python -m ipykernel install --user --name pharmatoxai-conda --display-name "Python (PharmaToxAI · Conda)"
jupyter lab
```

Run these commands inside the cloned PharmaToxAI directory. If using only `conda`, replace `mamba create` with `conda create`. With micromamba, use `micromamba create` and `micromamba activate`, then run the same Python commands.

### 3. JupyterLab with venv and pip

From the cloned repository on Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
python -m ipykernel install --user --name pharmatoxai-venv --display-name "Python (PharmaToxAI · venv)"
python -m jupyter lab
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[notebooks]"
.\.venv\Scripts\python.exe -m ipykernel install --user --name pharmatoxai-venv --display-name "Python (PharmaToxAI - venv)"
.\.venv\Scripts\python.exe -m jupyter lab
```

**Jupyter Notebook (classic interface):** from the same environment, install `notebook` if needed, then run `python -m jupyter notebook` (or `uv run jupyter notebook` after installing the `notebook` package in the uv environment). JupyterLab is the recommended default.

### 4. Verify imports inside a notebook

Run this in the **first cell** of your `.ipynb` file, regardless of the environment manager:

```python
import sys
import importlib.metadata as metadata
from rdkit import Chem
from pharmatoxai.featurization import calculate_2d_descriptors

print("Python:", sys.executable)
print("PharmaToxAI:", metadata.version("pharmatoxai"))
print("RDKit:", metadata.version("rdkit"))

smiles = "CCO"  # Ethanol; minimal smoke test
assert Chem.MolFromSmiles(smiles) is not None
properties = calculate_2d_descriptors(smiles)
assert isinstance(properties, dict) and properties
print("Descriptor count:", len(properties))
print("Example:", list(properties.items())[:5])
```

The `sys.executable` path must point to the expected `.venv` or Conda environment. The kernel can differ from the Python interpreter used to launch the Jupyter server. **If an import fails in a notebook but works in a terminal, first check the selected kernel.** Restart the kernel after installing or upgrading packages.

### 5. Running a Python script (terminal, VS Code or scheduler)

Create `analysis.py` in your own working directory:

```python
from pathlib import Path
import pandas as pd
from pharmatoxai.featurization import calculate_2d_descriptors

smiles = ["CCO", "CC(=O)O", "c1ccccc1"]
rows = [{"SMILES": smi, **calculate_2d_descriptors(smi)} for smi in smiles]
table = pd.DataFrame(rows)
table.to_csv(Path("descriptors.csv"), index=False)
print(f"Saved {len(table)} molecules and {len(table.columns) - 1} descriptors")
```

This smoke example does not require downloading a dataset and writes `descriptors.csv` to the **current working directory**. Run it with your chosen environment (assuming the script is in the directory you run the command from):

```bash
# uv project (inside the PharmaToxAI checkout):
uv run python analysis.py

# Conda/Mamba environment, from any directory:
conda run -n pharmatoxai python analysis.py

# venv, on Linux/macOS:
.venv/bin/python analysis.py

# venv, on Windows PowerShell:
# .\.venv\Scripts\python.exe analysis.py
```

For Conda, `conda activate pharmatoxai` followed by `python analysis.py` is equivalent. On Windows, the Conda or uv launch methods work from PowerShell as well; use the appropriate environment Python rather than whichever `python` happens to be on `PATH`.

In **VS Code / Positron**, open the project folder, run **Python: Select Interpreter** and choose `.venv/bin/python` (Linux/macOS), `.venv\Scripts\python.exe` (Windows), or the Python executable inside your Conda environment. For notebooks, select the matching kernel separately. A VS Code terminal and a notebook can use different environments.

### 6. Updating, reproducing and troubleshooting an environment

```bash
# uv (from the checkout; retain desired extras):
git pull --ff-only
uv sync --python 3.11 --extra notebooks
uv pip check --python .venv/bin/python

# Conda/Mamba (from the checkout, after activating the environment):
git pull --ff-only
python -m pip install -e ".[notebooks]"
python -m pip check

# venv/pip (from the checkout, after activating the environment):
git pull --ff-only
python -m pip install -e ".[notebooks]"
python -m pip check
```

If `uv run python -m pip check` reports `No module named pip`, run `uv pip check --python .venv/bin/python` instead (on Windows: `.venv\Scripts\python.exe`). `uv sync` can alter installed packages to match the project's specified extras. For reproducible projects, commit and use a tested `uv.lock` or export an explicit environment specification; package version ranges alone do not fix a unique environment.

**Common problems:**

| Symptom | Likely cause and check |
| --- | --- |
| `ModuleNotFoundError: pharmatoxai` | Wrong Python/kernel, or package not installed in that environment. Check `sys.executable` and `python -m pip show pharmatoxai` (or `uv pip list`). |
| Jupyter uses another Python | Select the named kernel; check `jupyter kernelspec list` and reinstall `ipykernel` from the intended interpreter. |
| `No module named ipykernel` | Install the `notebooks` extra in the selected environment. |
| NumPy / RDKit ABI errors | Avoid unmanaged upgrades to NumPy 2 with older RDKit wheels. The supplied Conda YAML uses NumPy 1.x; verify versions. |
| PaDEL does not start | Install a supported Java runtime and check `java -version`. |
| xTB calculations fail | Install the external `xtb` binary and check `xtb --version`. |
| CUDA not available | Check drivers, PyTorch build, and `python -c "import torch; print(torch.cuda.is_available())"`. |
| Notebook uses outdated source after editing | Restart the kernel; editable installs expose source changes but do not automatically reload imported modules. |

For a full QSAR workflow, continue with [Quick Start](#quick-start) and the [API reference](docs/API_REFERENCE.md).


### 7. Audit all local PharmaToxAI installations

If you have installed PharmaToxAI in several Python environments, run the standalone
diagnostic from the repository root. The launcher needs only Python 3.11 or 3.12
and the standard library; PharmaToxAI does not need to be installed in the
launching interpreter. No packages or models are downloaded or installed by the
script.

```bash
python scripts/check_installations.py
# Include a dependency consistency check (pip check) in each installation:
python scripts/check_installations.py --pip-check
# Save a machine-readable report:
python scripts/check_installations.py --json > pharmatoxai-installations.json
```

The script discovers the current Python, Python executables on PATH, Conda/Mamba/
micromamba environments, local venv/uv project environments, uv-managed Python
and tool environments, and Jupyter kernels with absolute Python paths. On
Windows, the Python launcher is also queried when present. It groups interpreter
aliases belonging to the same environment and runs each check in a separate
process.

To include environments stored elsewhere, add a project directory (searched
one level deep) or an explicit interpreter. Both options can be repeated:

```bash
python scripts/check_installations.py --root ~/Documents --root ~/projects
python scripts/check_installations.py --python /path/to/env/bin/python
```

Windows PowerShell example:

```powershell
python scripts/check_installations.py --root "$HOME\Documents" --python "C:\path\to\env\Scripts\python.exe"
```

Each report includes the interpreter, package location and version, Python
compatibility, core scientific imports (NumPy, pandas, RDKit, SciPy, scikit-learn,
PyTorch), and a functional PharmaToxAI descriptor calculation using ethanol
(`CCO`, molecular weight approximately 46.07 g/mol). Additional package
discoverability, Java/xTB on PATH and PyTorch CUDA availability are reported
separately; their presence does not guarantee that every feature works.

| Status | Meaning |
| --- | --- |
| `OK` | Installed and passed the basic functional checks |
| `BROKEN` | Installed, but a required check failed |
| `NOT_INSTALLED` | No PharmaToxAI module or distribution detected |
| `PROBE_ERROR` | Interpreter could not be executed or checked (including timeout) |

Exit codes: `0` = at least one working installation and no failures; `1` =
broken installation or probe error; `2` = no installation detected. Use
`--timeout 180` to allow more time per probe on slower machines. Discovery warnings
are reported separately; `--pip-check` can also flag unrelated dependency
conflicts in the environment.

Only run this script against trusted local environments: it executes discovered
Python interpreters and imports packages. It does not search the entire disk,
activate Conda hooks, or inspect Docker/remote environments automatically.
Run it inside the container or remote machine to audit those installations.
For kernels launched through wrappers or using relative Python paths, give
the real interpreter with `--python`. The checks are smoke tests rather than
a replacement for the full test suite.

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
