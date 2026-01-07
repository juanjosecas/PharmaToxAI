# Comparación entre `first_code_idea` y `src/pharmatoxai`

**Fecha:** 2026-01-07  
**Propósito:** Identificar ideas, estrategias y funciones valiosas de `first_code_idea` que podrían replicarse en el código actual de `src/pharmatoxai` sin modificaciones disruptivas.

---

## Resumen Ejecutivo

El directorio `first_code_idea` contiene notebooks prototipo que representan la fase inicial de desarrollo del framework PharmaToxAI. Estos notebooks fueron posteriormente refactorizados para consolidar funciones comunes en `notebook_utils.py`, eliminando ~440 líneas de código duplicado.

El código actual en `src/pharmatoxai` es más maduro, modular y robusto, con mejor manejo de errores, documentación completa y APIs consistentes. Sin embargo, existen **varias ideas y estrategias útiles** en `first_code_idea` que pueden mejorar el código actual sin cambios disruptivos.

---

## 1. Funciones Útiles en `notebook_utils.py` No Presentes en `src/pharmatoxai`

### 1.1. **Conversión de CAS a SMILES** (`cas_to_smiles`)

**Ubicación original:** `first_code_idea/notebook_utils.py` (líneas 84-99)

**Descripción:**
```python
def cas_to_smiles(cas: str) -> Optional[str]:
    """
    Convert CAS number to SMILES using cirpy service.
    
    Parameters:
        cas: CAS registry number
        
    Returns:
        SMILES string or None if conversion fails
    """
    try:
        import cirpy
        smiles = cirpy.resolve(cas, 'smiles')
        return smiles
    except Exception:
        return None
```

**Por qué es útil:**
- Muchos datasets farmacológicos/toxicológicos solo tienen números CAS (Chemical Abstracts Service).
- Permite convertir automáticamente CAS → SMILES sin herramientas externas.
- Usa el servicio web NIH CACTUS (cirpy), que es gratuito y accesible.

**Dónde incluirla:**
- `src/pharmatoxai/curation.py` o en un nuevo módulo `src/pharmatoxai/identifiers.py`

**Modificaciones no disruptivas:**
- Agregar como función independiente con documentación clara.
- No modifica funciones existentes.
- Opcional: agregar cache para evitar consultas repetidas.

**Ejemplo de uso:**
```python
from pharmatoxai.curation import cas_to_smiles

df['SMILES'] = df['CAS'].apply(cas_to_smiles)
df = df.dropna(subset=['SMILES'])
```

---

### 1.2. **Cálculo de Descriptores RDKit Básicos** (`calc_basic_rdkit_descriptors`)

**Ubicación original:** `first_code_idea/notebook_utils.py` (líneas 146-173)

**Descripción:**
Calcula un conjunto fijo de 11 descriptores moleculares básicos con nombres consistentes:
- MolWt, LogP, TPSA, HBD, HBA
- NumRings, NumRotBonds, FracCSP3
- NumHeavyAtoms, FormalCharge, AromaticProportion

**Por qué es útil:**
- **Conjunto curado y fijo** de descriptores para EDA rápido.
- **Nombres consistentes** entre análisis (siempre usa `DESCRIPTOR_NAMES`).
- Más liviano que calcular todos los descriptores RDKit (>200).
- Útil para visualizaciones rápidas (t-SNE, PCA) en notebooks.

**Dónde incluirla:**
- `src/pharmatoxai/featurization.py` como función adicional: `calculate_basic_descriptors_dataframe()`

**Diferencias con código actual:**
- El código actual tiene `calculate_2d_descriptors()` que calcula 20+ descriptores (más completo).
- `calc_basic_rdkit_descriptors()` es más simple y liviano (11 descriptores).

**Modificación no disruptiva:**
- Agregar como wrapper o variante de `calculate_2d_descriptors()` con parámetro `subset='basic'`.
- No reemplazar la función existente, solo agregar opción simplificada.

**Ejemplo de implementación:**
```python
def calculate_basic_descriptors_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
) -> pd.DataFrame:
    """
    Calculate a fixed set of 11 basic RDKit descriptors for EDA.
    
    Lighter alternative to calculate_2d_descriptors().
    Useful for quick chemical space visualization.
    
    Descriptors: MolWt, LogP, TPSA, HBD, HBA, NumRings, 
                 NumRotBonds, FracCSP3, NumHeavyAtoms, 
                 FormalCharge, AromaticProportion
    """
    # Implementation similar to notebook_utils.py
    pass
```

---

### 1.3. **Detección Automática de Columnas Categóricas** (`detectar_categoricas`)

**Ubicación original:** `first_code_idea/notebook_utils.py` (líneas 249-264)

**Descripción:**
```python
def detectar_categoricas(df: pd.DataFrame, umbral_unico: int = 10) -> list:
    """
    Detect categorical columns in a DataFrame.
    
    Parameters:
        df: Input DataFrame
        umbral_unico: Threshold for unique values to consider column categorical
        
    Returns:
        List of column names detected as categorical
    """
    categoricas = []
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].nunique() <= umbral_unico:
            categoricas.append(col)
    return categoricas
```

**Por qué es útil:**
- Automatiza la detección de variables categóricas vs continuas.
- Útil para EDA automático y preprocesamiento inteligente.
- Evita errores al tratar columnas numéricas discretas como continuas.

**Dónde incluirla:**
- `src/pharmatoxai/eda.py` como función de inspección.

**Modificación no disruptiva:**
- Agregar como función auxiliar para EDA.
- Útil en pipelines automáticos de análisis exploratorio.

**Ejemplo de uso:**
```python
from pharmatoxai.eda import detect_categorical_columns

categorical_cols = detect_categorical_columns(df, threshold=10)
continuous_cols = [c for c in df.columns if c not in categorical_cols]
```

---

### 1.4. **Función para Guardar DataFrames** (`save_dataframe`)

**Ubicación original:** `first_code_idea/notebook_utils.py` (líneas 53-77)

**Comparación con código actual:**
- `src/pharmatoxai/data_io.py` ya tiene `save_data()` con funcionalidad similar.
- La implementación actual es más robusta (mejor manejo de errores).

**Recomendación:** ✅ Ya cubierta en el código actual. No agregar.

---

## 2. Estrategias de los Notebooks que Podrían Mejorar el Código Actual

### 2.1. **Patrón de Configuración de Columnas**

**Ubicación:** Usado en notebooks `1a_EDA-continua.ipynb`, `1b_EDA-categorica.ipynb`

**Descripción:**
Los notebooks definen claramente columnas clave al inicio:
```python
SMILES_COL = "SMILES"
TARGET_COL = "Activity"
```

**Por qué es útil:**
- Hace explícito qué columnas se usan en el análisis.
- Facilita la reproducibilidad y adaptación a nuevos datasets.
- Evita "magic strings" dispersos en el código.

**Dónde aplicarlo:**
- Los módulos actuales ya usan este patrón (parámetros `smiles_col`, `target_col`).
- ✅ **Ya implementado correctamente.**

---

### 2.2. **Validación Incremental con `tqdm`**

**Ubicación:** Usado en notebooks para validación de SMILES

**Descripción:**
Los notebooks usan `tqdm` para mostrar progreso en operaciones largas:
```python
from tqdm import tqdm
valid_smiles = []
for smi in tqdm(df['SMILES'], desc="Validating SMILES"):
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        valid_smiles.append(smi)
```

**Por qué es útil:**
- Feedback visual en operaciones largas (importante en notebooks).
- Ayuda a detectar si un proceso se atascó.

**Dónde aplicarlo:**
- `src/pharmatoxai/curation.py` en `standard_smiles()` ya usa `print()` para progreso.
- **Mejora no disruptiva:** Agregar parámetro opcional `verbose=True` con barra de progreso.

**Ejemplo de implementación:**
```python
def standard_smiles(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    verbose: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """
    Parameters:
        verbose: If True, show progress bar during curation.
    """
    if verbose:
        from tqdm import tqdm
        # Wrap iteration with tqdm
    # ... resto del código
```

**Recomendación:** Mejora opcional, no crítica. Útil para usuarios finales.

---

### 2.3. **Workflow de EDA con Descriptores Básicos + t-SNE**

**Ubicación:** Notebooks `1a_EDA-continua.ipynb`, `1b_EDA-categorica.ipynb`

**Descripción:**
Los notebooks siguen un patrón estándar de EDA:
1. Validar SMILES
2. Calcular descriptores básicos (11 descriptores)
3. Visualizar espacio químico con t-SNE coloreado por target
4. Analizar correlaciones

**Por qué es útil:**
- Workflow rápido y efectivo para entender un nuevo dataset.
- Usa un conjunto mínimo de descriptores (rápido de calcular).
- Apropiado para exploración inicial antes de modelado.

**Dónde aplicarlo:**
- `src/pharmatoxai/eda.py` ya tiene funciones individuales (PCA, t-SNE, correlaciones).
- **Mejora no disruptiva:** Agregar función de alto nivel `quick_eda()` que ejecute el workflow completo.

**Ejemplo de implementación:**
```python
def quick_chemical_space_eda(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: Optional[str] = None,
    method: str = "tsne",  # "tsne", "pca", "umap"
) -> Dict[str, Any]:
    """
    Perform rapid chemical space EDA with basic descriptors.
    
    Workflow:
    1. Calculate 11 basic RDKit descriptors
    2. Dimensionality reduction (t-SNE, PCA, or UMAP)
    3. Plot chemical space colored by target
    4. Return descriptor correlation matrix
    
    Returns:
        Dictionary with:
        - descriptors_df: DataFrame with descriptors
        - embedding: 2D projection coordinates
        - correlation_matrix: Descriptor correlations
        - plot: matplotlib figure
    """
    # Implementation
    pass
```

**Recomendación:** ⭐ **Alta prioridad.** Útil para usuarios que quieren exploración rápida.

---

### 2.4. **Detección y Diagnóstico de Desbalance de Clases**

**Ubicación:** Notebook `1b_EDA-categorica.ipynb`

**Descripción:**
El notebook calcula métricas automáticas de desbalance:
- Número efectivo de clases
- Ratios de desbalance
- Recomendaciones automáticas (SMOTE, class_weight, etc.)

**Ejemplo del notebook:**
```python
# Effective number of classes (diversity measure)
counts = df[TARGET_COL].value_counts()
probs = counts / counts.sum()
effective_classes = np.exp(-np.sum(probs * np.log(probs + 1e-10)))

# Imbalance ratio
max_class = counts.max()
min_class = counts.min()
imbalance_ratio = max_class / min_class

print(f"Effective number of classes: {effective_classes:.2f}")
print(f"Imbalance ratio: {imbalance_ratio:.2f}")

if imbalance_ratio > 10:
    print("⚠️ Severe imbalance detected. Consider SMOTE or class weighting.")
```

**Por qué es útil:**
- Diagnóstico automático de problemas de desbalance.
- Útil antes de entrenar modelos de clasificación.
- Guía al usuario hacia soluciones apropiadas.

**Dónde aplicarlo:**
- `src/pharmatoxai/eda.py` en función `target_summary()` o nueva función `class_balance_diagnosis()`.

**Modificación no disruptiva:**
- Agregar función diagnóstica que no modifica datos, solo reporta.

**Ejemplo de implementación:**
```python
def diagnose_class_imbalance(
    df: pd.DataFrame,
    target_col: str,
    severe_threshold: float = 10.0,
) -> Dict[str, Any]:
    """
    Diagnose class imbalance in classification targets.
    
    Returns:
        Dictionary with:
        - class_counts: Frequency per class
        - effective_n_classes: Shannon diversity measure
        - imbalance_ratio: max_class / min_class
        - is_severe: bool indicating if imbalance > threshold
        - recommendations: list of strings with suggested actions
    """
    # Implementation
    pass
```

**Recomendación:** ⭐ **Alta prioridad.** Útil para clasificación.

---

## 3. Patrones de Documentación y Comentarios

### 3.1. **Comentarios en Español para Usuarios Hispanohablantes**

**Observación:**
Los notebooks en `first_code_idea` usan comentarios en español:
```python
# configurar las columnas claves
SMILES_COL = "SMILES"
TARGET_COL = "ActivDiff"  # Cambiar según el dataset
```

**Consideración:**
- El código en `src/pharmatoxai` usa docstrings en inglés (estándar internacional).
- Los notebooks pueden mantener comentarios en español para usuarios locales.

**Recomendación:**
- Mantener código fuente (`src/`) en inglés (buena práctica internacional).
- Notebooks de ejemplo pueden estar en español si el público objetivo es hispanohablante.
- Considerar crear notebooks de ejemplo en ambos idiomas.

---

### 3.2. **Bloques de Código Etiquetados**

**Observación:**
Los notebooks usan bloques claros:
```python
# =======================
# BLOQUE: Validación de SMILES
# =======================
```

**Por qué es útil:**
- Mejora legibilidad en notebooks largos.
- Facilita navegación y comprensión.

**Recomendación:**
- ✅ Mantener este patrón en notebooks de ejemplo/tutoriales.
- No aplicar en código fuente (usar funciones y docstrings en su lugar).

---

## 4. Ideas de Funcionalidad No Implementadas en `src/pharmatoxai`

### 4.1. **Integración con TDC (Therapeutics Data Commons)**

**Ubicación:** Notebooks `0_DataRetrieving.ipynb`, `TherapeuticsDataCommons.ipynb`

**Descripción:**
Los notebooks demuestran cómo usar PyTDC para acceder a datasets ADMET curados:
```python
from tdc.single_pred import ADME

data = ADME(name='Caco2_Wang')
df = data.get_data()
```

**Por qué es útil:**
- Acceso rápido a datasets ADMET estándar.
- Benchmarking reproducible.
- Validación cruzada con literatura.

**Dónde aplicarlo:**
- Crear módulo opcional `src/pharmatoxai/datasets.py` para wrappers de TDC.
- No disruptivo: módulo independiente, opcional.

**Ejemplo de implementación:**
```python
# src/pharmatoxai/datasets.py
def load_tdc_dataset(name: str, task_type: str = "ADME") -> pd.DataFrame:
    """
    Load a dataset from Therapeutics Data Commons.
    
    Parameters:
        name: Dataset name (e.g., 'Caco2_Wang', 'Lipophilicity_AstraZeneca')
        task_type: TDC task type ('ADME', 'Tox', 'HTS', etc.)
    
    Returns:
        DataFrame with SMILES and target columns
        
    Requires: PyTDC (pip install PyTDC)
    """
    try:
        from tdc.single_pred import ADME, Tox, HTS
        # Implementation
    except ImportError:
        raise ImportError("PyTDC is required. Install with: pip install PyTDC")
```

**Recomendación:** ⭐ **Alta prioridad.** Mejora significativa de usabilidad.

---

### 4.2. **Guardado de Artifacts Intermedios**

**Ubicación:** Notebooks guardan resultados intermedios (SMILES validados, descriptores, etc.)

**Por qué es útil:**
- Evita recalcular pasos costosos.
- Facilita reproducibilidad.
- Útil en workflows largos.

**Dónde aplicarlo:**
- Las funciones actuales ya retornan DataFrames que se pueden guardar.
- **Mejora no disruptiva:** Agregar parámetro opcional `output_path` en funciones clave.

**Ejemplo:**
```python
def standard_smiles(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    output_path: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Parameters:
        output_path: If provided, save result to this path.
    """
    result = # ... proceso de curación
    
    if output_path:
        from pharmatoxai.data_io import save_data
        save_data(result, output_path)
    
    return result
```

**Recomendación:** Opcional. Útil pero no crítico (el usuario puede guardar manualmente).

---

## 5. Resumen de Recomendaciones Priorizadas

### ⭐ **Alta Prioridad (Implementar primero)**

1. **Agregar `cas_to_smiles()` a `curation.py`**
   - Función independiente, no disruptiva.
   - Alta utilidad para datasets farmacológicos.
   - Requiere: dependencia `cirpy` (agregar a `requirements.txt` como opcional).

2. **Agregar `quick_chemical_space_eda()` a `eda.py`**
   - Workflow completo de EDA rápido.
   - Usa descriptores básicos + t-SNE/PCA.
   - No modifica funciones existentes.

3. **Agregar `diagnose_class_imbalance()` a `eda.py`**
   - Diagnóstico automático de desbalance.
   - Recomendaciones automáticas.
   - Útil para usuarios menos expertos.

4. **Crear módulo `datasets.py` con integración TDC**
   - Módulo independiente opcional.
   - Wrapper para PyTDC.
   - Facilita benchmarking.

### 🔶 **Media Prioridad (Mejoras útiles)**

5. **Agregar `calculate_basic_descriptors_dataframe()` a `featurization.py`**
   - Variante ligera de descriptores para EDA.
   - Conjunto fijo de 11 descriptores.
   - Útil para exploración rápida.

6. **Agregar parámetro `verbose` con `tqdm` en funciones largas**
   - Mejora experiencia de usuario.
   - No modifica comportamiento por defecto.

7. **Agregar `detect_categorical_columns()` a `eda.py`**
   - Detección automática de tipo de variable.
   - Útil en pipelines automáticos.

### 🟢 **Baja Prioridad (Opcional)**

8. **Parámetro `output_path` en funciones principales**
   - Guardado automático de resultados.
   - El usuario puede guardar manualmente con facilidad.

9. **Notebooks de ejemplo en español**
   - Útil si el público objetivo es hispanohablante.
   - No afecta código fuente.

---

## 6. Plan de Implementación No Disruptivo

### Fase 1: Funciones Independientes (Sin Modificar Código Existente)

**Archivo:** `src/pharmatoxai/curation.py`
- Agregar `cas_to_smiles()` al final del archivo.
- Actualizar `__init__.py` para exportar la función.
- Agregar `cirpy` a `requirements.txt` como dependencia opcional.

**Archivo:** `src/pharmatoxai/eda.py`
- Agregar `quick_chemical_space_eda()`.
- Agregar `diagnose_class_imbalance()`.
- Agregar `detect_categorical_columns()`.
- No modificar funciones existentes.

**Archivo:** `src/pharmatoxai/featurization.py`
- Agregar `calculate_basic_descriptors_dataframe()`.
- No modificar `calculate_2d_descriptors()` existente.

**Archivo (nuevo):** `src/pharmatoxai/datasets.py`
- Crear módulo nuevo para integración TDC.
- Agregar `load_tdc_dataset()`.
- Agregar dependencia opcional `PyTDC`.

### Fase 2: Mejoras Opcionales (Parámetros Adicionales)

**Archivo:** `src/pharmatoxai/curation.py`
- Agregar parámetro `verbose=True` en `standard_smiles()`.
- Mantener comportamiento por defecto.

### Fase 3: Documentación

- Actualizar README.md con nuevas funciones.
- Crear notebooks de ejemplo:
  - `examples/01_quick_eda.ipynb`
  - `examples/02_tdc_integration.ipynb`
  - `examples/03_cas_to_smiles.ipynb`

---

## 7. Dependencias Adicionales

Agregar a `requirements.txt`:
```
# Optional: CAS to SMILES conversion
cirpy>=1.0.2

# Optional: Therapeutics Data Commons
PyTDC>=0.4.0

# Optional: Progress bars
tqdm>=4.65.0
```

Marcar como opcionales en documentación:
```bash
# For CAS conversion
pip install cirpy

# For TDC datasets
pip install PyTDC
```

---

## 8. Conclusiones

El análisis identifica **7 funciones/estrategias de alta y media prioridad** que pueden mejorar significativamente `src/pharmatoxai` sin modificaciones disruptivas:

✅ **Ventajas:**
- Todas las mejoras son funciones nuevas independientes.
- No modifican APIs existentes.
- No rompen código usuario.
- Mejoran usabilidad y cobertura funcional.

✅ **Sin riesgos:**
- Implementación incremental (fase a fase).
- Dependencias opcionales (no obligatorias).
- Backward compatible al 100%.

⭐ **Impacto esperado:**
- Facilita adopción por usuarios nuevos (EDA rápido).
- Cubre casos de uso comunes (datasets con CAS, TDC).
- Mantiene filosofía del proyecto (código simple y explícito).

---

**Siguiente paso recomendado:** Implementar funciones de **Fase 1** (alta prioridad) comenzando por `cas_to_smiles()` y `quick_chemical_space_eda()`.
