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
uses only activity labels, not molecular similarity: it is an activity-aware
baseline inspired by ACA, not a reproduction of structurally gated ACANet.
See https://www.nature.com/articles/s41467-026-75713-2.

Use curated, comparable, uncensored endpoints. Keep test data outside training
and hyperparameter selection. Internal validation is random; scaffold-aware
internal validation and structural triplet mining are future work.
Returned aggregate performance is not external test performance.

History includes triplet count, empty batches, regression loss and ranking loss.
Validation and early stopping use MSE. A custom model must support
forward(x, return_embeddings=True) returning predictions and embeddings.
No new dependency is required beyond the existing PyTorch backend.

Compare with loss="mse" on identical splits and seeds; evaluate global RMSE,
cliff RMSE and pairwise delta errors using existing activity-cliff evaluation.
No predictive improvement is assumed.
