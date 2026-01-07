# Resumen de la Comparación: first_code_idea vs src/pharmatoxai

**Fecha:** 2026-01-07  
**Objetivo:** Identificar ideas valiosas de `first_code_idea` para replicar en el código actual de forma no disruptiva.

---

## 📋 Documento Principal

Para el análisis completo y detallado en inglés, consultar: **[COMPARISON_FIRST_CODE_IDEA.md](COMPARISON_FIRST_CODE_IDEA.md)**

---

## 🎯 Resumen Ejecutivo

Se han identificado **7 mejoras prioritarias** que pueden agregarse al código actual (`src/pharmatoxai`) sin modificar las funciones existentes:

---

## ⭐ Alta Prioridad

### 1. Conversión de CAS a SMILES
- **Función:** `cas_to_smiles(cas: str) -> Optional[str]`
- **Ubicación sugerida:** `src/pharmatoxai/curation.py`
- **Utilidad:** Convierte números CAS a SMILES usando el servicio NIH CACTUS
- **Por qué:** Muchos datasets farmacológicos solo tienen números CAS
- **Dependencia:** `cirpy` (opcional)

### 2. EDA Rápido del Espacio Químico
- **Función:** `quick_chemical_space_eda()`
- **Ubicación sugerida:** `src/pharmatoxai/eda.py`
- **Utilidad:** Workflow completo de exploración rápida:
  - Calcula 11 descriptores básicos
  - Genera t-SNE/PCA/UMAP
  - Visualiza espacio químico
  - Retorna matriz de correlaciones
- **Por qué:** Facilita exploración inicial de nuevos datasets

### 3. Diagnóstico de Desbalance de Clases
- **Función:** `diagnose_class_imbalance()`
- **Ubicación sugerida:** `src/pharmatoxai/eda.py`
- **Utilidad:** Diagnóstico automático de desbalance en clasificación:
  - Número efectivo de clases
  - Ratio de desbalance
  - Recomendaciones automáticas (SMOTE, class_weight)
- **Por qué:** Ayuda a detectar problemas antes de entrenar modelos

### 4. Integración con Therapeutics Data Commons (TDC)
- **Módulo nuevo:** `src/pharmatoxai/datasets.py`
- **Función:** `load_tdc_dataset(name, task_type)`
- **Utilidad:** Acceso directo a datasets ADMET curados
- **Por qué:** Facilita benchmarking y reproducibilidad
- **Dependencia:** `PyTDC` (opcional)

---

## 🔶 Media Prioridad

### 5. Descriptores Básicos Ligeros
- **Función:** `calculate_basic_descriptors_dataframe()`
- **Ubicación sugerida:** `src/pharmatoxai/featurization.py`
- **Utilidad:** Calcula solo 11 descriptores básicos (más rápido para EDA)
- **Por qué:** Alternativa ligera a `calculate_2d_descriptors()` (20+ descriptores)

### 6. Barras de Progreso
- **Mejora:** Agregar parámetro `verbose=True` con `tqdm`
- **Ubicaciones:** Funciones de larga duración (curation, featurization)
- **Por qué:** Mejor experiencia de usuario en operaciones largas

### 7. Detección Automática de Columnas Categóricas
- **Función:** `detect_categorical_columns()`
- **Ubicación sugerida:** `src/pharmatoxai/eda.py`
- **Utilidad:** Detecta automáticamente variables categóricas vs continuas
- **Por qué:** Útil en pipelines automáticos

---

## ✅ Ventajas de las Mejoras Propuestas

1. **No disruptivas:** Todas son funciones nuevas, no modifican código existente
2. **Independientes:** Se pueden implementar una por una
3. **Opcionales:** No requieren cambios obligatorios en workflows existentes
4. **Backward compatible:** No rompen código de usuarios actuales
5. **Incrementales:** Implementación por fases

---

## 📦 Dependencias Adicionales (Opcionales)

Agregar a `requirements.txt` como opcionales:

```txt
# Optional: CAS to SMILES conversion
cirpy>=1.0.2

# Optional: Therapeutics Data Commons
PyTDC>=0.4.0

# Optional: Progress bars
tqdm>=4.65.0
```

---

## 🚀 Plan de Implementación Sugerido

### Fase 1: Funciones Independientes
1. Agregar `cas_to_smiles()` a `curation.py`
2. Agregar `quick_chemical_space_eda()` a `eda.py`
3. Agregar `diagnose_class_imbalance()` a `eda.py`
4. Crear módulo `datasets.py` con integración TDC

### Fase 2: Mejoras Opcionales
5. Agregar `calculate_basic_descriptors_dataframe()` a `featurization.py`
6. Agregar parámetro `verbose` en funciones largas
7. Agregar `detect_categorical_columns()` a `eda.py`

### Fase 3: Documentación y Ejemplos
- Actualizar README.md
- Crear notebooks de ejemplo:
  - `examples/01_quick_eda.ipynb`
  - `examples/02_tdc_integration.ipynb`
  - `examples/03_cas_to_smiles.ipynb`

---

## 📊 Comparación de Código

### Lo que `first_code_idea` tiene y `src/pharmatoxai` no:

| Funcionalidad | first_code_idea | src/pharmatoxai | Acción |
|--------------|-----------------|-----------------|--------|
| Conversión CAS → SMILES | ✅ | ❌ | ➕ Agregar |
| EDA rápido integrado | ✅ | ⚠️ Parcial | ➕ Agregar workflow completo |
| Diagnóstico de desbalance | ✅ | ❌ | ➕ Agregar |
| Integración TDC | ✅ | ❌ | ➕ Agregar módulo |
| Descriptores básicos (11) | ✅ | ⚠️ Tiene 20+ | ➕ Agregar variante ligera |
| Detección auto de categóricas | ✅ | ❌ | ➕ Agregar |

### Lo que `src/pharmatoxai` tiene mejor que `first_code_idea`:

| Aspecto | first_code_idea | src/pharmatoxai |
|---------|----------------|-----------------|
| Modularidad | ⚠️ Notebooks | ✅ Módulos independientes |
| Manejo de errores | ⚠️ Básico | ✅ Robusto |
| Documentación | ⚠️ Comentarios | ✅ Docstrings completas |
| APIs consistentes | ⚠️ Variable | ✅ Estandarizada |
| Testing | ❌ | ⚠️ Scripts de test |
| Paralelización | ❌ | ✅ Curation paralela |
| Splitting avanzado | ❌ | ✅ Scaffold, estratificado |
| Alertas estructurales | ❌ | ✅ PAINS, warheads |
| Applicability Domain | ❌ | ✅ Completo |

---

## 💡 Conclusión

El análisis identifica mejoras valiosas de `first_code_idea` que pueden **enriquecer** `src/pharmatoxai` sin modificar su arquitectura sólida:

✅ **Agregar:** 7 funciones/módulos nuevos para casos de uso comunes  
✅ **Mantener:** Toda la funcionalidad y APIs existentes  
✅ **Mejorar:** Usabilidad para usuarios nuevos y workflows rápidos  

La implementación puede hacerse de forma **incremental y segura**, agregando funcionalidad sin riesgo de romper código existente.

---

## 📚 Referencias

- **Análisis detallado:** [COMPARISON_FIRST_CODE_IDEA.md](COMPARISON_FIRST_CODE_IDEA.md)
- **Documentación first_code_idea:** [first_code_idea/README.md](first_code_idea/README.md)
- **Refactoring summary:** [first_code_idea/REFACTORING_SUMMARY.md](first_code_idea/REFACTORING_SUMMARY.md)
- **Notebooks abstract:** [first_code_idea/NOTEBOOKS_ABSTRACT.md](first_code_idea/NOTEBOOKS_ABSTRACT.md)
