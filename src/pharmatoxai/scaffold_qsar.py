"""Optional scaffold-local QSAR on top of any fitted sklearn-compatible estimator.

The global model is always available; local models are trained only on
adequately populated cyclic Bemis-Murcko families. No test-set fitting.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.base import clone


def scaffold_key(smiles: str) -> tuple[str, str | None]:
    """Return (CYCLIC|ACYCLIC|INVALID, scaffold SMILES or None)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return "INVALID", None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID", None
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return ("CYCLIC", scaffold) if scaffold else ("ACYCLIC", None)


class ScaffoldAwareQSAR:
    """Fit global and optional local models using the same descriptor matrix.

    Parameters
    ----------
    estimator : sklearn-compatible unfitted estimator
        Must implement fit/predict. For classification, optionally predict_proba.
    min_local_samples : int
        Minimum compounds per cyclic scaffold to fit a local estimator.
    min_local_classes : int
        Minimum distinct labels for a classification local estimator.
    similarity_threshold : float
        Minimum maximum Morgan/Tanimoto similarity to a *training* analogue
        within the same scaffold for local routing.
    local_weight : float
        Fixed blend weight; tune only using out-of-fold training predictions.
        1.0 selects local model without blending.
    """

    def __init__(self, estimator, min_local_samples=20, min_local_classes=2,
                 similarity_threshold=0.4, local_weight=1.0):
        if min_local_samples < 2:
            raise ValueError("min_local_samples must be >= 2")
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be in [0, 1]")
        if not 0 <= local_weight <= 1:
            raise ValueError("local_weight must be in [0, 1]")
        self.estimator = estimator
        self.min_local_samples = min_local_samples
        self.min_local_classes = min_local_classes
        self.similarity_threshold = similarity_threshold
        self.local_weight = local_weight

    @staticmethod
    def _validate(X, smiles):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        smiles = pd.Series(smiles).reset_index(drop=True)
        if len(X) != len(smiles):
            raise ValueError("X and smiles must have identical lengths")
        return X.reset_index(drop=True), smiles

    def fit(self, X, y, smiles):
        X, smiles = self._validate(X, smiles)
        y = pd.Series(y).reset_index(drop=True)
        if len(y) != len(X):
            raise ValueError("X and y must have identical lengths")
        if y.isna().any():
            raise ValueError("Missing target values are not allowed")
        self.feature_names_ = list(X.columns)
        self.global_model_ = clone(self.estimator).fit(X, y)
        self.local_models_ = {}
        self.local_fps_ = {}
        self.scaffold_counts_ = {}
        self.generator_ = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.is_classifier_ = hasattr(self.global_model_, "classes_")
        self.classes_ = getattr(self.global_model_, "classes_", None)
        groups = {}
        for i, smi in enumerate(smiles):
            status, key = scaffold_key(smi)
            if status == "CYCLIC":
                groups.setdefault(key, []).append(i)
        self.scaffold_counts_ = {k: len(v) for k, v in groups.items()}
        for key, indices in groups.items():
            if len(indices) < self.min_local_samples:
                continue
            if self.is_classifier_:
                if y.iloc[indices].nunique() < self.min_local_classes:
                    continue
                # Do not fit a classifier lacking global classes.
                if set(y.iloc[indices]) != set(self.classes_):
                    continue
            try:
                model = clone(self.estimator).fit(X.iloc[indices], y.iloc[indices])
            except ValueError:
                continue
            fps = [self.generator_.GetFingerprint(Chem.MolFromSmiles(smiles.iloc[i]))
                   for i in indices]
            self.local_models_[key] = model
            self.local_fps_[key] = fps
        return self

    def _routing(self, smiles):
        routes = []
        for smi in smiles:
            status, key = scaffold_key(smi)
            similarity = np.nan
            use_local = False
            if status == "CYCLIC" and key in self.local_models_:
                mol = Chem.MolFromSmiles(smi)
                fp = self.generator_.GetFingerprint(mol)
                similarity = max(DataStructs.BulkTanimotoSimilarity(fp, self.local_fps_[key]))
                use_local = similarity >= self.similarity_threshold
            routes.append((status, key, similarity, use_local))
        return routes

    def _predict(self, X, smiles, probabilities=False):
        if not hasattr(self, "global_model_"):
            raise ValueError("Model must be fitted before prediction")
        X, smiles = self._validate(X, smiles)
        if list(X.columns) != self.feature_names_:
            raise ValueError("Descriptor columns/order differ from training")
        routes = self._routing(smiles)
        if probabilities:
            if not self.is_classifier_ or not hasattr(self.global_model_, "predict_proba"):
                raise ValueError("Probability prediction is unavailable")
            out = np.asarray(self.global_model_.predict_proba(X), dtype=float)
        else:
            out = np.asarray(self.global_model_.predict(X)).copy()\n            if not self.is_classifier_:\n                out = out.astype(float)
        for key in self.local_models_:
            indices = [i for i, route in enumerate(routes) if route[3] and route[1] == key]
            if not indices:
                continue
            model = self.local_models_[key]
            subset = X.iloc[indices]
            if probabilities:
                if not hasattr(model, "predict_proba"):
                    continue
                local = np.asarray(model.predict_proba(subset), dtype=float)
                if not np.array_equal(model.classes_, self.classes_):
                    continue
                out[indices] = (1 - self.local_weight) * out[indices] + self.local_weight * local
            elif not self.is_classifier_:
                local = np.asarray(model.predict(subset))
                out[indices] = (1 - self.local_weight) * out[indices] + self.local_weight * local
            else:
                # For classification, blend probabilities rather than class labels.
                if self.local_weight == 1:
                    out[indices] = model.predict(subset)
        return out, routes

    def predict(self, X, smiles):
        if self.is_classifier_ and self.local_weight != 1:
            proba = self.predict_proba(X, smiles)
            return self.classes_[np.argmax(proba, axis=1)]
        return self._predict(X, smiles)[0]

    def predict_proba(self, X, smiles):
        return self._predict(X, smiles, probabilities=True)[0]

    def predict_with_routing(self, X, smiles):
        predictions = self.predict(X, smiles)
        _, routes = self._predict(X, smiles)
        return pd.DataFrame({
            "prediction": predictions,
            "scaffold_status": [r[0] for r in routes],
            "scaffold": [r[1] for r in routes],
            "nearest_local_similarity": [r[2] for r in routes],
            "model_used": ["local" if r[3] else "global" for r in routes],
        }, index=X.index)

    def save(self, path):
        """Save trusted model artifacts only; joblib/pickle is unsafe for untrusted files."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("Saved object is not ScaffoldAwareQSAR")
        return model
