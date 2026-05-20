# Molfeat featurization (opcional)

Este módulo agrega **soporte opcional** para featurización molecular moderna en PharmaToxAI mediante `molfeat`.

## Qué agrega

- Fingerprints alternativos con `FPVecTransformer` (ECFP, FCFP, MACCS).
- Descriptores 2D con `MoleculeTransformer` (`desc2D`).
- Pharmacophore 2D (si está soportado por la versión instalada).
- Embeddings pretrained opcionales (ChemBERTa y Graphormer) como funciones auxiliares.
- Utilidad de concatenación para bloques densos/sparse.

## Qué **NO** reemplaza

- No reemplaza la featurización legacy de PharmaToxAI.
- No modifica `training.py` ni pipelines existentes.
- No altera notebooks existentes salvo que se invoque explícitamente este nuevo módulo.

## Instalación opcional

```bash
pip install molfeat datamol
```

Si no instalas esas dependencias, el resto del repositorio sigue funcionando igual.

## Uso mínimo

```python
import pandas as pd
from pharmatoxai.molfeat_featurization import featurize_ecfp_molfeat, featurize_rdkit_2d_molfeat

smiles = pd.Series(["CCO", "c1ccccc1"])
X_fp = featurize_ecfp_molfeat(smiles, n_bits=512)
X_desc = featurize_rdkit_2d_molfeat(smiles)
```

## Embeddings pretrained

Los embeddings pretrained están desacoplados y no se mezclan automáticamente con descriptores clásicos.

```python
from pharmatoxai.molfeat_featurization import featurize_chemberta
X_emb = featurize_chemberta(smiles, batch_size=16, pooling="mean")
```

## Compatibilidad ML clásico

- `sklearn`: DataFrame denso y matrices sparse.
- `LightGBM`: compatible con sparse matrix.
- `XGBoost`: compatible con sparse matrix.

Ver ejemplo completo en `examples/molfeat_example.py`.
