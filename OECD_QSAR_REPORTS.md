# OECD QSAR Reports Guide

This guide maps a typical QSAR workflow to the OECD principles and the QMRF (QSAR Model Reporting Format) using the current PharmaToxAI module layout.

## QSAR Workflow Mapping (PharmaToxAI)

1. **Data ingestion**
   - `pharmatoxai.data_io.load_data`

2. **Chemical curation**
   - `pharmatoxai.curation.stdsmi`
   - `pharmatoxai.curation.deduplicate_smiles`

3. **Dataset inspection**
   - `pharmatoxai.eda.configure_columns`
   - `pharmatoxai.eda.basic_counts`
   - `pharmatoxai.eda.target_summary`

4. **Feature generation**
   - `pharmatoxai.featurization.calculate_descriptors_dataframe`
   - `pharmatoxai.featurization.generate_fingerprints_dataframe`

5. **Feature cleaning**
   - `pharmatoxai.feature_cleaning.clean_descriptors`
   - `pharmatoxai.feature_cleaning.DataCleaner`

6. **Train/test splitting**
   - `pharmatoxai.splitting.stratified_split`
   - `pharmatoxai.splitting.scaffold_split`
   - `pharmatoxai.splitting.random_split`

7. **Modeling**
   - `pharmatoxai.training.train_model`
   - `pharmatoxai.training.get_default_params`

8. **Evaluation**
   - `pharmatoxai.evaluation.evaluate_model`
   - `pharmatoxai.evaluation.calculate_metrics`
   - `pharmatoxai.evaluation.applicability_domain`

9. **Interpretation and visualization**
   - `pharmatoxai.eda.correlation_matrix`
   - `pharmatoxai.eda.run_pca`, `pharmatoxai.eda.run_umap`, `pharmatoxai.eda.run_tsne`
   - `pharmatoxai.eda.plot_scaffold_frequencies`, `pharmatoxai.eda.plot_top_scaffolds`

## Example Template (Updated Imports)

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import stdsmi
from pharmatoxai.eda import configure_columns, basic_counts, target_summary
from pharmatoxai.featurization import (
    generate_fingerprints_dataframe,
    calculate_descriptors_dataframe,
)
from pharmatoxai.feature_cleaning import clean_descriptors, DataCleaner
from pharmatoxai.splitting import stratified_split
from pharmatoxai.training import train_model
from pharmatoxai.evaluation import evaluate_model

# 1. Load data
_df = load_data('your_dataset.csv')

# 2. Curate SMILES
_df = stdsmi(_df, smiles_col='SMILES')

# 3. Inspect
config = configure_columns(_df, smiles_col='SMILES_clean', target_col='Activity')
counts = basic_counts(_df, 'SMILES_clean', 'Activity')
summary = target_summary(_df, 'Activity')

# 4. Features
_df_fp = generate_fingerprints_dataframe(_df, smiles_col='SMILES_clean')
_df_desc = calculate_descriptors_dataframe(_df, smiles_col='SMILES_clean')

# 5. Cleaning
X_clean = clean_descriptors(_df_desc.select_dtypes('number'))

# 6. Split
train_idx, test_idx, train_df, test_df = stratified_split(_df, target_col='Activity')

# 7. Train
model = train_model(train_df.drop(columns=['Activity']), train_df['Activity'])

# 8. Evaluate
metrics = evaluate_model(model, test_df.drop(columns=['Activity']), test_df['Activity'])
```

## Notes

- The legacy module files (`load_data.py`, `standardize.py`, `descriptors.py`, `fingerprints.py`, `preprocessing.py`, `cleaning.py`, `dataset_info.py`, `structure_plots.py`) were removed in favor of consolidated modules.
- Import from the new module layout shown above.
