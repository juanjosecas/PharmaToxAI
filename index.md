---
layout: default
title: PharmaToxAI
---

# PharmaToxAI

A modular toolkit for QSAR, QSPR, ADMET, molecular safety, and cheminformatics workflows.

## Documentation

Start with the [documentation index](docs/README.md) or go directly to the [API reference](docs/API_REFERENCE.md).

Common topics:

- [Training](docs/training.md)
- [Evaluation and applicability domain](docs/evaluation.md)
- [Model persistence and ONNX export](docs/model_persistence.md)
- [Inference](docs/inference.md)
- [Read-across](docs/read_across.md)
- [Regression uncertainty](docs/uncertainty.md)
- [Featurization](docs/featurization.md)
- [Chemical curation](docs/curation.md)

## ONNX browser demo

PharmaToxAI can export compatible scikit-learn models to ONNX:

```python
from pharmatoxai.model_persistence import save_model

saved = save_model(
    model=model,
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    output_path="models",
    model_name="tox_model",
    output_format="onnx",
)

print(saved["onnx"])
```

The [ONNX browser demo](demo/) can load that `model.onnx` directly in the browser and run inference without a Python backend.

The optional `metadata.json` created by PharmaToxAI can also be loaded to recover feature names and the expected feature count.

## Repository

Source code, issues, releases, notebooks, and examples remain in the main GitHub repository.
