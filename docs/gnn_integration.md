# DeepChem GNN integration

Optional install: `pip install -e '.[deepchem]'`. AttentiveFP also
requires a compatible DGL / DGL-LifeSci backend.

```python
from pharmatoxai.training import train_qsar_regression
from pharmatoxai.model_persistence import save_model
from pharmatoxai.inference import batch_predict

# X_train, X_test, X_new must be DataFrames with a SMILES column.
result = train_qsar_regression(
    X_train, y_train, model_type="attentivefp", tune=False,
    estimator_kwargs={"smiles_col": "SMILES", "epochs": 20}
)
saved = save_model(result["model"], X_train, X_test, y_train, y_test,
                   output_path="models", model_name="attentivefp_qsar")
prediction = batch_predict("models/attentivefp_qsar", [X_new])
```

D-MPNN: set `model_type="dmpnn"`. This initial integration supports single-target
regression only. It has no GNN cross-validation, hyperparameter tuning,
target transformations, or integrated AD support. Verify DeepChem and DGL
compatibility with a real train/save/reload/predict smoke test before release.
