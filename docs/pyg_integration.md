# Native PyG graph QSAR (experimental)

Install with `pip install -e '.[pyg]'`. Verify the installed PyTorch/PyG
versions and CUDA support in your environment. Input is a DataFrame with a
SMILES column, after molecular curation and external splitting.

```python
from pharmatoxai.nn_training import train_gnn_regression
from pharmatoxai.evaluation import evaluate_model, explain_with_shap
from pharmatoxai.model_persistence import save_model, load_model
from pharmatoxai.inference import batch_predict

result = train_gnn_regression(
    X_train, y_train, loss="aca",
    aca_config={"structural": True, "similarity_threshold": 0.8},
    batch_strategy="analogue", epochs=40, random_state=42,
)
model = result["model"]
metrics = evaluate_model(model, X_test, y_test)
model.fit_ad(X_train, n_components=0.95)
flags = model.predict_ad(X_test)
latent_shap = explain_with_shap(model, X_train, X_test)
atom_explanation = model.explain_atoms(X_test["SMILES"].iloc[0])
save_model(model, X_train, X_test, y_train, y_test,
           model_name="gine", metrics=metrics, ad_flags=flags)
loaded = load_model("saved_models/gine", load_ad_info=True)
predictions = batch_predict("saved_models/gine", [X_test])
```

Alternatively use train_qsar_regression(model_type="pyg_gine", tune=False,
run_rfe=False, estimator_kwargs=...). Existing DeepChem models remain separate.
The GINE encoder uses a fixed 44-node/14-edge one-hot schema, bidirectional
bonds, mean pooling and a linear prediction head. No external descriptor scaling
is used. MSE is the default. ACA and analogue sampling reuse existing modules.

AD is calibrated in learned embedding space on the exact fitted training rows;
it is not a chemical similarity AD or a calibrated uncertainty estimate.
SHAP is exact interventional attribution of the linear head to latent dimensions,
not atom SHAP. The graph explanation uses integrated gradients with zero
feature baseline and fixed topology; report completeness error and do not
interpret it as causal chemical evidence. The SHAP dispatch returns a
shap.Explanation rather than the tabular plotting result.

Persistence uses the existing joblib model format, CPU weights and standard
metadata/data/AD artifacts. Load only trusted packages with compatible versions.
ONNX is unsupported. Single-target regression, fixed epochs, external
validation only; internal early stopping, classification, tuning integration,
hybrid descriptors and chemical AD are future work. Tests must be run in a
PyG-enabled environment before release.
