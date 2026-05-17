# Frontend desacoplado para PharmaToxAI

Este directorio implementa una capa web **parásita** que consume funciones existentes de `src/pharmatoxai` sin modificar el codebase original.

## Estructura

- `api/main.py`: FastAPI con endpoints `/predict`, `/batch_predict`, `/descriptors`, `/explain`, `/draw`.
- `services/inference_service.py`: wrappers no invasivos sobre módulos existentes.
- `templates/index.html` + `static/`: UI minimalista (HTML/CSS/JS vanilla).

## Ejecutar localmente

```bash
PYTHONPATH=src uvicorn frontend.api.main:app --reload --port 8000
```

Abrir: `http://127.0.0.1:8000`

## Ejemplo request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "content-type: application/json" \
  -d '{"smiles":["CCO","c1ccccc1"]}'
```

## Ejemplo response (resumido)

```json
{
  "task_type": "regression",
  "rows": [
    {"SMILES":"CCO","prediction":0.12,"In_AD":true}
  ]
}
```

## Notas

- No se modifica `src/`, `notebooks/` ni scripts existentes.
- Si el modelo por defecto no existe, pasar `model_path` en `/predict`.
