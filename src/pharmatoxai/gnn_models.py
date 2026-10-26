"""DeepChem GNN adapter for the PharmaToxAI training/persistence APIs.

Input X: pandas DataFrame containing a SMILES column, or iterable of SMILES.
Requires pharmatoxai[deepchem] and the appropriate DeepChem torch backend.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


class GraphQSARRegressor:
    """Single-endpoint DeepChem AttentiveFP or D-MPNN regressor."""

    def __init__(self, model_type="attentivefp", smiles_col="SMILES",
                 epochs=40, batch_size=32, learning_rate=0.001,
                 random_state=42, model_kwargs=None):
        if model_type not in ("attentivefp", "dmpnn"):
            raise ValueError("Expected attentivefp or dmpnn")
        self.model_type = model_type
        self.smiles_col = smiles_col
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self.model_kwargs = dict(model_kwargs or {})
        self._model = None

    def _smiles(self, X):
        if hasattr(X, "columns"):
            if self.smiles_col not in X.columns:
                raise ValueError(f"Missing SMILES column: {self.smiles_col}")
            return list(X[self.smiles_col])
        return list(X)

    def _dataset(self, X, y=None):
        import deepchem as dc
        from pharmatoxai.graph_featurization import featurize_graphs
        smiles = self._smiles(X)
        graphs = featurize_graphs(smiles, method=("molgraphconv" if self.model_type == "attentivefp" else "dmpnn"))
        labels = np.zeros((len(smiles), 1), dtype=float) if y is None else np.asarray(y, dtype=float).reshape(-1, 1)
        if len(labels) != len(graphs) or not np.isfinite(labels).all():
            raise ValueError("Labels must be finite and aligned with molecules")
        return dc.data.NumpyDataset(X=np.asarray(graphs, dtype=object), y=labels, ids=np.asarray(smiles))

    def _create_model(self, model_dir=None):
        import deepchem as dc
        cls = dc.models.AttentiveFPModel if self.model_type == "attentivefp" else dc.models.DMPNNModel
        kwargs = dict(self.model_kwargs)
        for k in ("mode", "n_tasks", "batch_size", "learning_rate", "model_dir"):
            if k in kwargs:
                raise ValueError(f"Reserved model_kwargs key: {k}")
        return cls(mode="regression", n_tasks=1, batch_size=self.batch_size,
                   learning_rate=self.learning_rate, model_dir=model_dir, **kwargs)

    def fit(self, X, y):
        import torch
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        dataset = self._dataset(X, y)
        self._model = self._create_model()
        self._model.fit(dataset, nb_epoch=self.epochs)
        return self

    def predict(self, X):
        if self._model is None:
            raise ValueError("GNN is not fitted")
        dataset = self._dataset(X)
        prediction = np.asarray(self._model.predict(dataset)).reshape(-1)
        if len(prediction) != len(dataset):
            raise ValueError("Prediction count mismatch")
        return prediction

    def save(self, directory):
        if self._model is None:
            raise ValueError("GNN is not fitted")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self._model.save_checkpoint()
        import shutil
        checkpoint_files = list(Path(self._model.model_dir).glob("checkpoint*.pt"))
        if not checkpoint_files:
            raise FileNotFoundError("DeepChem checkpoint not found")
        for checkpoint in checkpoint_files:
            shutil.copy2(checkpoint, path / checkpoint.name)
        config = {k: getattr(self, k) for k in
                  ("model_type", "smiles_col", "epochs", "batch_size",
                   "learning_rate", "random_state", "model_kwargs")}
        (path / "gnn_config.json").write_text(json.dumps(config, indent=2))
        return {"model": str(path), "metadata": str(path / "gnn_config.json")}

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        config = json.loads((path / "gnn_config.json").read_text())
        instance = cls(**config)
        instance._model = instance._create_model(model_dir=str(path))
        instance._model.restore()
        return instance
