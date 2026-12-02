# Activity-aware MLP regression (experimental)

```python
from pharmatoxai.nn_training import train_nn_regression

result = train_nn_regression(
    X_train, y_train, loss="aca",
    aca_config={"alpha": 0.1, "lower": 0.2, "upper": 1.0},
    random_state=42,
)
```

The default remains MSE. The optional objective adds a triplet hinge ranking
penalty with activity-dependent margin to MSE. Thresholds are in the original
target units and must be chosen for each endpoint. The current implementation
uses only activity labels by default; optional structural gating is described below.
This is an ACA-inspired variant, not an exact reproduction of ACANet.
See https://www.nature.com/articles/s41467-026-75713-2.

Use curated, comparable, uncensored endpoints. Keep test data outside training
and hyperparameter selection. Internal validation defaults to random; scaffold and explicit group validation are available.
MMP-based mining is future work.
Returned aggregate performance is not external test performance.

History includes triplet count, empty batches, regression loss and ranking loss.
Validation and early stopping use MSE. A custom model must support
forward(x, return_embeddings=True) returning predictions and embeddings.
No new dependency is required beyond the existing PyTorch backend.

Compare with loss="mse" on identical splits and seeds; evaluate global RMSE,
cliff RMSE and pairwise delta errors using existing activity-cliff evaluation.
No predictive improvement is assumed.


## Structural gating

```python
result = train_nn_regression(
    X_train, y_train, loss="aca", smiles=smiles_train,
    aca_config={"alpha": 0.1, "lower": 0.2, "upper": 1.0,
                "similarity_threshold": 0.8, "radius": 2,
                "n_bits": 2048, "use_chirality": True},
    random_state=42,
)
```

Both anchor-positive and anchor-negative pairs must satisfy the Tanimoto
threshold. Fingerprints are unscaled and used only for training triplet
selection. SMILES must align positionally with X and y. Fingerprints are
generated for the internal training subset and travel with shuffled batches.
Random batches may contain few eligible triplets; inspect the history.
This gate is a deliberate variant, not the original ACANet structural gate.


## Group validation and analogue batches

```python
result = train_nn_regression(
    X_train, y_train, loss="aca", smiles=smiles_train,
    validation_strategy="scaffold", batch_strategy="analogue",
    aca_config={"similarity_threshold": 0.8},
    random_state=42,
)
```

Use validation_strategy="group" with validation_groups for custom group labels.
Scaffold validation is also available for MSE. GroupShuffleSplit partitions
groups, so the sample fraction can differ from val_split. All acyclic
molecules share one conservative group; use explicit groups for other policies.
Analogue batches greedily select nearest remaining Morgan neighbours to a
random seed, visiting every training row once per epoch. They do not guarantee
activity triplets or threshold satisfaction. Random batching remains the default.
The sampler has quadratic worst-case time and is intended for moderate datasets.
Compare MSE and ACA on identical external and internal splits.
