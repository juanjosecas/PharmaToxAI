# PharmaToxAI Streamlit App

Interfaz web ligera para workflows QSAR/QSPR reutilizando funciones existentes de `pharmatoxai`.

## Ejecutar

```bash
streamlit run apps/streamlit_app.py
```

## Variables de entorno

```bash
PHARMATOXAI_DATA_DIR=data
PHARMATOXAI_MODEL_DIR=models
PHARMATOXAI_OUTPUT_DIR=outputs
PHARMATOXAI_REPORT_DIR=reports
```

## Formatos esperados

- CSV con columna SMILES.
- Modelo serializado compatible con `pharmatoxai.model_persistence.load_model` o `pickle/joblib`.

## Limitaciones actuales

- Interpretabilidad SHAP quedó como integración básica (mensaje/placeholder).
- La app usa las features calculadas en sesión; no reconstruye pipelines complejos automáticamente.
- Si el modelo requiere preprocesado externo, puede haber incompatibilidad de features.

## Módulos reutilizados

- `pharmatoxai.curation` (`is_valid_smiles`)
- `pharmatoxai.featurization` (`calculate_descriptors_dataframe`, `generate_fingerprints_dataframe`)
- `pharmatoxai.model_persistence` (`load_model`, `list_saved_models`)
- `pharmatoxai.evaluation` (`evaluate_model`, `evaluate_classification_model`)
