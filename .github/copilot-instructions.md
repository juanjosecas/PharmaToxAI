This repository is a scientific Python framework for QSAR / QSPR / ADMET modeling.

PRIMARY GOAL
Produce simple, explicit, and auditable scientific code.
Correctness and clarity are more important than cleverness or abstraction.

GLOBAL RULES (MANDATORY)

- Prefer plain functions over classes.
- Do NOT introduce design patterns, inheritance, or abstractions unless explicitly requested.
- Keep functions short and single-purpose.
- Avoid “magic” behavior, heuristics, or automation not explicitly specified.
- Never modify data silently.
- Fail explicitly (ValueError or None), never silently recover.
- Never use emojis 

DEPENDENCIES

- Use ONLY existing project dependencies.
- Unless a new function needs a specific dependency, do NOT add new libraries.
- Do NOT suggest alternative frameworks or tools.
- If a function can be replaced with an already existing one in the codebase, prefer that over introducing new implementations.
- Always check for existing utilities in the codebase before suggesting new ones.
- Always check if all the external new added dependencies are already in the `requirements.txt` file, if not, add them.

CODE STYLE

- Write readable, boring, human linear code.
- No metaprogramming.
- No hidden state.
- No implicit defaults beyond those explicitly stated.
- No logging frameworks.
- No prints unless explicitly requested.

HUMAN READABILITY (MANDATORY)

- Code must be written for a human reader first, the computer second.
- Prefer explicit names over short or clever ones.
- Avoid compact or dense expressions if they reduce readability.
- Intermediate variables are preferred when they clarify intent.
- If a line requires a comment to be understood, rewrite the code instead.
- A reader unfamiliar with the implementation should understand what the code does by reading it once, top to bottom.

NOTEBOOKS (MANDATORY)

- Notebooks are considered scientific documents, not scripts.
- Each notebook cell must have a clear purpose.
- Prefer multiple simple cells over one complex cell.
- Avoid hidden state: cell execution order must not matter.
- Variable reuse across distant cells is discouraged.
- Intermediate results should be named explicitly, not reused implicitly.
- Plots and tables must be interpretable without reading the code.
- Notebooks must be readable top-to-bottom as a narrative.

SCIENTIFIC CONSTRAINTS

- Chemical logic must be preserved (charges, stereochemistry, tautomer rules).
- Do NOT infer chemistry or modify molecules unless explicitly instructed.
- Descriptor calculation must be deterministic.
- Dataset splits must avoid information leakage.
- Applicability Domain is mandatory for model evaluation when requested.

MODULE DESIGN

- One module = one responsibility.
- Do not merge unrelated concerns (e.g. EDA with modeling).
- Respect existing module APIs exactly.
- Do not refactor existing code unless explicitly instructed.

EDA-SPECIFIC

- EDA is for inspection, not modeling.
- No automatic clustering, binning, or normalization unless requested.
- Prefer explicit plots and summaries over pipelines.

TESTING

- New modules must be testable in isolation.
- Do not create integration tests unless requested.

DOCSTRINGS (MANDATORY)

- Every public function MUST include a docstring.
- A public function is any function not prefixed with `_`.
- Docstrings are mandatory for:
  - functions
  - module-level APIs
- Docstrings must be written at definition time, not added later.

Docstrings MUST describe:

- Purpose of the function (one sentence).
- Parameters: name and meaning (types only if non-obvious).
- Return value and meaning.

Docstrings MUST NOT:

- Contain placeholders (e.g. TODO, FIXME).
- Restate the function name without explanation.
- Describe implementation details.

Code without required docstrings is considered incomplete.

AGENT BEHAVIOR

- When acting as Copilot Agent:
  - Propose a plan before modifying files.
  - Modify only the files explicitly requested.
  - Do not expand scope beyond the request.

# Copilot instructions — PharmaToxAI (concise)

This file gives focused, project-specific guidance for AI coding agents contributing to PharmaToxAI.

## 1) Big picture

- Purpose: reproducible QSAR/QSPR/ADMET tooling (curation → featurization → cleaning → split → train → evaluate).
- Key modules: `src/pharmatoxai/{data_io.py, curation.py, featurization.py, feature_cleaning.py, alerts.py, splitting.py, training.py, evaluation.py, eda.py}`.

## 2) High-value developer workflows

- Install: `pip install -r requirements.txt` (project expects RDKit, XGBoost, LightGBM, UMAP).
- Run notebooks: `jupyter notebook notebooks/` (three notebooks show canonical flows and examples).
- Reproducible runs: functions should accept and propagate `random_state`; training utilities set fixed seeds by default.

## 3) Project-specific conventions (do not invent alternatives)

- Prefer plain functions (module-level). Avoid introducing classes unless explicitly requested.
- One module = one responsibility; keep API surface minimal and stable.
- Do NOT add new dependencies; use only packages listed in `requirements.txt`.
- Chemical operations must use RDKit utilities exposed in `curation.py`; do not change chemistry logic silently.
- Public functions MUST have complete docstrings at definition time (purpose, parameters, return).

## 4) Common patterns & examples

- Data loading: `pharmatoxai.data_io.load_data(path)` → pandas.DataFrame with SMILES column.
- Curation: `pharmatoxai.curation.stdsmi(df, smiles_col='SMILES', keep_stereo=True)`
- Fingerprints: `pharmatoxai.featurization.generate_fingerprints_dataframe(df, smiles_col='SMILES_clean', radius=2, n_bits=2048)`
- Splitting: `pharmatoxai.splitting.stratified_split(...)`, `pharmatoxai.splitting.scaffold_split(...)`
- Training: `pharmatoxai.training.train_model(X, y, model_type='xgboost')`
- Alerts: `pharmatoxai.alerts.calculate_alerts(smiles)`

Example (canonical workflow):

```python
# python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import stdsmi
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.splitting import stratified_split

df = load_data('datasets/example.csv')
df = stdsmi(df, smiles_col='SMILES')
df_feat = generate_fingerprints_dataframe(df, smiles_col='SMILES_clean')
train_idx, test_idx, train_df, test_df = stratified_split(df_feat, target_col='Activity')
```

## 5) Safety checks & data rules

- Never alter SMILES/molecule columns silently; chemistry-changing operations must be explicit and documented.
- Descriptor calculations must be deterministic — preserve RNG seeds where used.
- For final validation prefer `scaffold_split` to avoid data leakage from scaffold sharing.
- When creating a function that uses models that dont manage NaNs (e.g. XGBoost), ensure it handles NaNs explicitly (e.g. imputation or error) rather than silently failing or producing NaN outputs. By adding options like manage_nans="median" with options like "drop" (droping the row sample), "median", "mean", "zero"


## 6) Tests & notebooks

- Notebooks in `/notebooks/` are canonical demos — model code and examples should mirror notebook cell structure.
- New functions must be unit-testable; avoid side-effects and global state.

## 7) When modifying repository files (agent behavior)

- Propose a brief plan before edits in PR description or commit message.
- Modify only explicitly requested files or a narrowly scoped set; avoid wide refactors.
- Keep changes minimal, well-documented, and backward compatible.
- Do not introduce new dependencies or abstractions without explicit instruction.
- Always check that all new dependencies are in `requirements.txt` if adding any new ones.
- Check that "from __future__ import annotations" is ALWAYS at the top of all .py files, if not, add it.

## 8) Key files to inspect when onboarding
- `src/pharmatoxai/data_io.py`: data loading utilities.
- `src/pharmatoxai/curation.py`: chemical curation functions.
- `src/pharmatoxai/featurization.py`: descriptor and fingerprint generation.
- `src/pharmatoxai/splitting.py`: dataset splitting strategies.
- `src/pharmatoxai/training.py`: model training utilities.
- `src/pharmatoxai/evaluation.py`: model evaluation metrics and functions.


---

If any section is unclear or you want more examples (size legends, plot conventions, or unit-test templates), tell me which part to expand.
