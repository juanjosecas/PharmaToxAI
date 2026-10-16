"""Frozen molecular Transformer embeddings for tabular ML and sequence CNNs.

Optional dependencies: torch, transformers, rdkit.
Related implementations (architectural references; no code copied):
- MolFeat pretrained encoders: https://github.com/datamol-io/molfeat
- scikit-fingerprints sklearn featurizers: https://github.com/MLCIL/scikit-fingerprints
- DeepChem molecular features: https://github.com/deepchem/deepchem
- Hugging Face Transformers: https://github.com/huggingface/transformers
- ChemBERTa model: https://huggingface.co/DeepChem/ChemBERTa-77M-MLM
"""
from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


@lru_cache(maxsize=4)
def _load_model(model_name, revision, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision)
    model.to(device).eval()
    return tokenizer, model


class MolecularTransformer(BaseEstimator, TransformerMixin):
    """Frozen Hugging Face encoder; returns pooled vectors or token tensors.

    Token output is a padded (N, max_length, D) array. Use transform_with_mask
    to obtain the attention mask needed for padding-aware CNN pooling.
    """

    def __init__(self, model_name="DeepChem/ChemBERTa-77M-MLM",
                 revision=None, output="pooled", pooling="mean",
                 batch_size=32, max_length=256, device="cpu",
                 canonicalize=False):
        self.model_name = model_name
        self.revision = revision
        self.output = output
        self.pooling = pooling
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.canonicalize = canonicalize

    def fit(self, X, y=None):
        return self

    def _smiles(self, X):
        from rdkit import Chem

        result = []
        for item in X:
            if not isinstance(item, str):
                raise ValueError("SMILES must be strings")
            mol = Chem.MolFromSmiles(item)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {item!r}")
            result.append(Chem.MolToSmiles(mol) if self.canonicalize else item)
        return result

    def transform_with_mask(self, X):
        import torch

        if self.output not in ("pooled", "tokens"):
            raise ValueError("output must be 'pooled' or 'tokens'")
        if self.pooling not in ("mean", "max", "cls"):
            raise ValueError("pooling must be 'mean', 'max', or 'cls'")
        if self.batch_size < 1 or self.max_length < 1:
            raise ValueError("batch_size and max_length must be positive")
        smiles = self._smiles(X)
        tokenizer, model = _load_model(self.model_name, self.revision, self.device)
        width = int(model.config.hidden_size)
        if not smiles:
            shape = (0, self.max_length, width) if self.output == "tokens" else (0, width)
            return np.empty(shape, dtype=np.float32), np.empty((0, self.max_length), dtype=bool)
        arrays, masks = [], []
        for start in range(0, len(smiles), self.batch_size):
            batch = smiles[start:start + self.batch_size]
            inputs = tokenizer(batch, padding="max_length", truncation=True,
                               max_length=self.max_length, return_tensors="pt")
            mask = inputs["attention_mask"].bool()
            masks.append(mask.numpy())
            with torch.inference_mode():
                hidden = model(**{k: v.to(self.device) for k, v in inputs.items()}).last_hidden_state
                active = mask.to(hidden.device).unsqueeze(-1)
                if self.output == "tokens":
                    out = hidden.masked_fill(~active, 0)
                elif self.pooling == "mean":
                    out = (hidden * active).sum(1) / active.sum(1).clamp(min=1)
                elif self.pooling == "max":
                    out = hidden.masked_fill(~active, torch.finfo(hidden.dtype).min).max(1).values
                else:
                    out = hidden[:, 0, :]
                arrays.append(out.float().cpu().numpy())
        return np.concatenate(arrays), np.concatenate(masks)

    def transform(self, X):
        return self.transform_with_mask(X)[0]

    def get_feature_names_out(self, input_features=None):
        if self.output != "pooled":
            raise ValueError("Token tensors do not have tabular feature names")
        _, model = _load_model(self.model_name, self.revision, self.device)
        return np.array([f"Transformer_{i}" for i in range(model.config.hidden_size)])
