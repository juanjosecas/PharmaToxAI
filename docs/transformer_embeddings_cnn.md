# Frozen Transformer features and token CNN

Optional installation:

```bash
pip install torch transformers rdkit scikit-learn
```

The new API is additive: existing `featurize_chemberta`,
`featurize_graphormer` and `molfeatures` remain unchanged.

## Tabular ML

```python
from pharmatoxai.transformer_featurization import MolecularTransformer
from sklearn.ensemble import RandomForestRegressor

smiles = ["CCO", "CC(=O)O", "c1ccccc1"]
y = [1.0, 2.0, 3.0]

featurizer = MolecularTransformer(output="pooled", pooling="mean")
X = featurizer.transform(smiles)
model = RandomForestRegressor(random_state=42).fit(X, y)
```

## CNN on contextual token embeddings

```python
import torch
from pharmatoxai.transformer_featurization import MolecularTransformer
from pharmatoxai.transformer_cnn import MolecularTokenCNN

encoder = MolecularTransformer(output="tokens", max_length=128)
tokens, mask = encoder.transform_with_mask(["CCO", "c1ccccc1"])
cnn = MolecularTokenCNN(embedding_dim=tokens.shape[-1], output_dim=1)
pred = cnn(torch.from_numpy(tokens), torch.from_numpy(mask))
```

The CNN trains only its convolutional head; the Transformer is frozen.
For a real experiment split molecules before model selection, cache embeddings
using the exact model revision and tokenizer settings, and fit downstream
models exclusively on training data. Evaluate scaffold splits and external
sets against Morgan fingerprints. The returned mask must accompany token
tensors to prevent pooling over padding. `output_dim=1` gives regression
or binary-classification logits (use an appropriate loss). This is not a
fine-tuning implementation. Models are downloaded on first use.
