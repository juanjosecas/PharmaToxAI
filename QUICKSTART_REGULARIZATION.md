# Quick Start - Regularización en PharmaToxAI

## Instalación (No Necesaria)

La regularización está integrada en `training.py`. No requiere dependencias adicionales.

## Uso Básico en 30 segundos

### Regresión

```python
from pharmatoxai.training import train_qsar_regression
import pandas as pd

# Tu data
X = pd.DataFrame(...)  # Features
y = pd.Series(...)     # Target

# Entrenamiento CON regularización
artifact = train_qsar_regression(
    X=X, y=y,
    model_type="random_forest",
    regularization_strength=1.0,  # ← ¡Aquí!
    cv=5
)

# Ver resultados
print(f"CV R²: {artifact['performance']['r2']:.4f}")
```

### Clasificación

```python
from pharmatoxai.training import train_qsar_classification

# Tu data
X = pd.DataFrame(...)  # Features
y = pd.Series(...)     # Target (0, 1, ...)

# Entrenamiento CON regularización
artifact = train_qsar_classification(
    X=X, y=y,
    model_type="xgboost",
    regularization_strength=1.5,  # ← ¡Aquí!
    cv=5
)

# Ver resultados
print(f"CV Accuracy: {artifact['cv_summary'].loc[0, 'Test_Mean']:.4f}")
```

## ¿Cuándo Usar? (3 Escenarios)

### 1️⃣ Overfitting Severo (Train >> CV)

```python
# PROBLEMA: Gap entre train y CV muy grande
artifact = train_qsar_regression(
    X=X, y=y,
    model_type="your_model",
    regularization_strength=2.0,  # Aumenta regularización
    cv=5
)
```

### 2️⃣ Dataset Pequeño (n < 150)

```python
# PROBLEMA: Pocos samples → modelo sobreajusta fácil
artifact = train_qsar_regression(
    X=X, y=y,
    model_type="random_forest",
    regularization_strength=1.5,
    run_rfe=True,  # Combinar con RFE para mayor robustez
    cv=5
)
```

### 3️⃣ Mejorar CV Score

```python
# OBJETIVO: Obtener mejor generalización
artifact = train_qsar_regression(
    X=X, y=y,
    model_type="xgboost",
    regularization_strength=1.0,  # Empieza con 1.0
    cv=5,
    tune=True  # Busca mejor hiperparámetro
)
```

## Valores Recomendados

| Situación | regularization_strength |
|-----------|------------------------|
| Sin problemas | `None` o `0.5` |
| Regularización ligera | `0.5 - 1.0` |
| Balanceado (recomendado) | `1.0 - 1.5` |
| Regularización moderada | `1.5 - 2.0` |
| Overfitting severo | `2.0 - 5.0` |
| Casos extremos | `5.0 - 10.0` |

## Comparación: Con vs Sin Regularización

```python
import pandas as pd
from pharmatoxai.training import train_qsar_regression

# Dataset pequeño con overfitting
X = ...  # pequeño dataset
y = ...

# Sin regularización
artifact_no_reg = train_qsar_regression(
    X=X, y=y,
    model_type="random_forest",
    cv=5
)
print(f"Sin reg: CV R² = {artifact_no_reg['performance']['r2']:.4f}")

# Con regularización
artifact_with_reg = train_qsar_regression(
    X=X, y=y,
    model_type="random_forest",
    regularization_strength=1.0,
    cv=5
)
print(f"Con reg: CV R² = {artifact_with_reg['performance']['r2']:.4f}")

# Comparar
print(f"Mejora: +{artifact_with_reg['performance']['r2'] - artifact_no_reg['performance']['r2']:.4f}")
```

## Modelos Soportados

### Regresión ✅
- `"xgboost"` - XGBoost (reg_alpha, reg_lambda)
- `"lgbm"` - LightGBM (reg_alpha, reg_lambda)
- `"random_forest"` - Random Forest (max_depth, min_samples_leaf)
- `"extra_trees"` - Extra Trees (max_depth, min_samples_leaf)
- `"gradient_boosting"` - Gradient Boosting (max_depth, min_samples_leaf)
- `"svr"` - Support Vector Regressor (C)
- `"lasso"` - Lasso (alpha)
- `"ridge"` - Ridge (alpha)
- `"elasticnet"` - ElasticNet (alpha)
- `"mlp"` - Neural Network (alpha)
- `"knn"` - K-Nearest Neighbors (n_neighbors)

### Clasificación ✅
- `"xgboost"` - XGBoost
- `"lgbm"` - LightGBM
- `"random_forest"` - Random Forest
- `"extra_trees"` - Extra Trees
- `"gradient_boosting"` - Gradient Boosting
- `"logistic"` - Logistic Regression (C)
- `"svc"` - Support Vector Classifier (C)
- `"mlp"` - Neural Network
- `"knn"` - K-Nearest Neighbors

## Compatibilidad

✅ Funciona con:
- `tune=True` (GridSearch/RandomSearch)
- `run_rfe=True` (Feature Selection)
- `target_transform="auto"` (Auto target transformation)
- `cv_repeats > 1` (Repeated K-Fold)
- `early_stopping_rounds` (Boosting early stopping)
- `use_smote=True` (Classification)

## Acceder a Metadatos

```python
# El parámetro se guarda en el artifact
artifact = train_qsar_regression(
    X=X, y=y,
    regularization_strength=1.5
)

# Acceder
reg_strength = artifact['training']['regularization_strength']
print(f"Regularization used: {reg_strength}")

# Parámetros finales del modelo
final_params = artifact['hyperparameters']
print(f"Alpha: {final_params.get('alpha')}")
```

## Troubleshooting

### P: ¿Cómo sé qué valor usar?
**R**: Comienza con `1.0` y observa CV scores. Si sigue siendo bajo, aumenta a `1.5` o `2.0`.

### P: ¿Funciona con todos los modelos?
**R**: No hay parámetros de regularización para: `naive_bayes`, `lda`, `qda`, `decision_tree`. Para estos, no tiene efecto.

### P: ¿Afecta al tiempo de entrenamiento?
**R**: No, se aplica antes del training. El cost es negligible.

### P: ¿Puedo combinarlo con otros parámetros?
**R**: Sí, es totalmente compatible con cualquier otro parámetro.

## Ejemplo Real

```python
import pandas as pd
from pharmatoxai.training import train_qsar_regression
from sklearn.datasets import make_regression

# Dataset de prueba
X, y = make_regression(n_samples=100, n_features=20, noise=5)
X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(20)])
y = pd.Series(y)

# Entrenamiento
result = train_qsar_regression(
    X=X,
    y=y,
    model_type="random_forest",
    regularization_strength=1.2,  # Regularización
    cv=5,
    random_state=42
)

print("=== RESULTADO ===")
print(f"R²: {result['performance']['r2']:.4f}")
print(f"RMSE: {result['performance']['rmse']:.4f}")
print(f"MAE: {result['performance']['mae']:.4f}")
print(f"\nRegularización aplicada: {result['training']['regularization_strength']}")
```

## Ver Documentación Completa

- **REGULARIZATION_GUIDE.md** - Guía detallada
- **test_regularization.py** - Suite de pruebas
- **CHANGES_SUMMARY.md** - Cambios técnicos

## Soporte

Para issues o preguntas sobre regularización:
1. Ver REGULARIZATION_GUIDE.md
2. Revisar test_regularization.py para ejemplos
3. Ejecutar test_regularization.py para verificar funcionalidad
