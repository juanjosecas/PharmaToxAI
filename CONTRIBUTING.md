# Contributing

Thanks for your interest in contributing to PharmaToxAI.

## Development Setup

```bash
git clone https://github.com/juanjosecas/PharmaToxAI.git
cd PharmaToxAI
pip install -r requirements.txt
```

## Module Layout

The library follows a QSAR workflow-aligned layout:

- `pharmatoxai.data_io` - Data loading
- `pharmatoxai.curation` - SMILES curation
- `pharmatoxai.featurization` - Descriptors and fingerprints
- `pharmatoxai.feature_cleaning` - Descriptor cleaning
- `pharmatoxai.splitting` - Train/test splitting
- `pharmatoxai.training` - Model training
- `pharmatoxai.evaluation` - Metrics and applicability domain
- `pharmatoxai.eda` - EDA, plots, scaffolds
- `pharmatoxai.alerts` - Chemical alerts

Use these modules directly; legacy wrapper modules were removed.

## Style Notes

- Keep functions focused and composable.
- Avoid adding new module wrappers; extend the consolidated modules instead.
- Prefer explicit imports from module files in examples and docs.

## Tests

If you add tests, keep them aligned with the new module paths.
