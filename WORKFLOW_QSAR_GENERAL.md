# Workflow General para Modelado QSAR con PharmaToxAI

## Introducción

Este documento describe el flujo de trabajo general para desarrollar modelos QSAR (Quantitative Structure-Activity Relationship) utilizando el framework PharmaToxAI. El objetivo es proporcionar una guía práctica que cubra desde la preparación de datos hasta la evaluación y reporte de resultados, incluyendo la identificación y solución de problemas comunes.

**Definición de QSAR**: Los modelos QSAR establecen relaciones matemáticas entre la estructura química de las moléculas (representada mediante descriptores moleculares) y sus propiedades biológicas o fisicoquímicas (actividad).

---

## 1. Carga y Exploración Inicial de Datos

### Objetivo
Importar el conjunto de datos y realizar una inspección inicial para comprender su estructura, calidad y características principales.

### Funciones de PharmaToxAI
- **`pharmatoxai.data_io.load_data()`**: Carga datos desde múltiples formatos (CSV, TSV, Parquet, Excel, Pickle, HDF5)
- **`pharmatoxai.eda.configure_columns()`**: Configura las columnas principales (SMILES, target)
- **`pharmatoxai.eda.basic_counts()`**: Conteo básico de muestras y valores únicos
- **`pharmatoxai.eda.target_summary()`**: Estadísticas descriptivas de la variable objetivo

### Qué revisar
- **Tamaño del dataset**: ¿Es suficiente para modelado? (mínimo recomendado: 100-200 compuestos)
- **Distribución del target**: ¿Es continua (regresión) o categórica (clasificación)?
- **Balance de clases**: En clasificación, verificar si hay desbalance
- **Valores faltantes**: Identificar columnas con NaN
- **Rango de actividad**: Para regresión, verificar el rango y distribución (normal, sesgada, bimodal)

### Problemas comunes
- **Dataset muy pequeño** (<50 compuestos): Alto riesgo de sobreajuste
- **Target muy sesgado**: Puede requerir transformación (log, Box-Cox)
- **Clases desbalanceadas**: Considerar técnicas de balanceo o métricas ajustadas

---

## 2. Curación Química (SMILES Standardization)

### Objetivo
Estandarizar las estructuras químicas para eliminar inconsistencias, ruido y duplicados que puedan afectar el modelado.

### Funciones de PharmaToxAI
- **`pharmatoxai.curation.standard_smiles()`**: Estandarización de SMILES (desconexión de metales, selección de fragmento mayor, normalización, tautómeros canónicos)
- **`pharmatoxai.curation.deduplicate_smiles()`**: Eliminación de duplicados con estrategias de agregación (mean, median, max, min)

### Qué revisar
- **SMILES inválidos**: Moléculas que RDKit no puede procesar
- **Sales y fragmentos**: Identificar y remover (o seleccionar el fragmento mayor)
- **Duplicados**: Moléculas idénticas con diferentes valores de actividad
- **Estereoquímica**: Decidir si preservar o ignorar isómeros

### Parámetros importantes
- `keep_stereo=True/False`: Preservar o eliminar información estereoquímica
- `tautomers=True`: Seleccionar el tautómero canónico
- `largest_fragment=True`: Quedarse con el fragmento más grande (útil para sales)

### Problemas comunes
- **Pérdida excesiva de datos**: >10-15% de moléculas inválidas sugiere problemas en el dataset original
- **Duplicados con valores discrepantes**: Puede indicar errores experimentales o condiciones diferentes

---

## 3. Análisis Exploratorio de Datos (EDA)

### Objetivo
Comprender la diversidad química del dataset, identificar patrones, outliers y posibles sesgos antes del modelado.

### Funciones de PharmaToxAI
- **`pharmatoxai.eda.chemical_space_embedding()`**: Proyección 2D/3D del espacio químico (PCA, t-SNE, UMAP)
- **`pharmatoxai.eda.run_kmeans()`**: Clustering para identificar grupos químicos
- **`pharmatoxai.eda.compute_scaffolds()`**: Análisis de scaffolds de Bemis-Murcko
- **`pharmatoxai.eda.plot_scaffold_frequencies()`**: Visualización de scaffolds frecuentes
- **`pharmatoxai.eda.correlation_matrix()`**: Matriz de correlación entre descriptores
- **`pharmatoxai.alerts.calculate_alerts()`**: Detección de alertas estructurales (PAINS, grupos reactivos)

### Qué revisar
- **Diversidad química**: ¿Hay clusters bien definidos? ¿El espacio químico está balanceado?
- **Outliers**: Moléculas muy diferentes del resto pueden ser problemáticas
- **Distribución de scaffolds**: ¿Hay scaffolds sobre-representados?
- **Alertas estructurales**: Identificar compuestos problemáticos (PAINS, warheads covalentes)
- **Correlación target-descriptores**: Identificar descriptores prometedores

### Problemas comunes
- **Espacio químico muy homogéneo**: Limita la capacidad de generalización
- **Outliers extremos**: Pueden dominar el modelado (considerar removerlos)
- **Scaffolds sobre-representados**: Riesgo de data leakage si no se usa scaffold splitting

---

## 4. Generación de Descriptores Moleculares (Featurization)

### Objetivo
Convertir las estructuras químicas en representaciones numéricas (features) que los algoritmos de machine learning puedan procesar.

### Funciones de PharmaToxAI
- **`pharmatoxai.featurization.generate_fingerprints_dataframe()`**: Fingerprints moleculares
  - Morgan (ECFP): `type='morgan'`, configurar `radius` (2-3) y `n_bits` (1024-4096)
  - MACCS Keys: `type='maccs'` (166 bits fijos)
- **`pharmatoxai.featurization.calculate_descriptors_dataframe()`**: Descriptores 2D fisicoquímicos
  - 20+ descriptores: MW, LogP, TPSA, HBA, HBD, rotatable bonds, aromatic fraction, etc.
- **`pharmatoxai.featurization.calculate_mordred_dataframe()`**: Descriptores Mordred (1800+ descriptores, requiere instalación)

### Qué considerar
- **Tipo de descriptor**:
  - **Fingerprints**: Capturan subestructuras locales, buenos para SAR local
  - **Descriptores 2D**: Capturan propiedades globales, interpretables
  - **Combinación**: Fingerprints + descriptores suele dar mejores resultados
- **Dimensionalidad**: Más features no siempre es mejor (curse of dimensionality)
- **Interpretabilidad vs performance**: Fingerprints son más potentes pero menos interpretables

### Problemas comunes
- **Descriptores constantes**: Todos los valores iguales (se eliminan en limpieza)
- **Muchos NaN**: Algunos descriptores fallan para ciertas estructuras
- **Alta correlación**: Redundancia entre descriptores

---

## 5. Limpieza y Preprocesamiento de Descriptores

### Objetivo
Eliminar descriptores problemáticos que puedan afectar negativamente el rendimiento del modelo o causar errores numéricos.

### Funciones de PharmaToxAI
- **`pharmatoxai.feature_cleaning.remove_nan_inf()`**: Eliminar columnas con NaN o infinitos
- **`pharmatoxai.feature_cleaning.remove_low_variance()`**: Eliminar descriptores con varianza muy baja (cuasi-constantes)
- **`pharmatoxai.feature_cleaning.remove_correlated()`**: Eliminar descriptores altamente correlacionados (threshold típico: 0.90-0.95)
- **`pharmatoxai.feature_cleaning.clean_vif()`**: Eliminar multicolinealidad mediante VIF (Variance Inflation Factor)
- **`pharmatoxai.feature_cleaning.clean_descriptors()`**: Pipeline completo de limpieza

### Parámetros recomendados
- `var_threshold=0.01`: Eliminar descriptores con varianza <1%
- `corr_threshold=0.95`: Eliminar descriptores con correlación >0.95
- `vif_threshold=10.0`: Eliminar descriptores con VIF >10

### Qué revisar
- **Número de descriptores eliminados**: Típico 20-40% de reducción
- **Descriptores remanentes**: Verificar que queden suficientes (ratio samples/features >5:1 es deseable)

### Problemas comunes
- **Eliminación excesiva**: >70% de descriptores eliminados sugiere problema en generación
- **Multicolinealidad residual**: Algunos modelos lineales son sensibles (Lasso, Ridge)
- **Información perdida**: Balance entre limpieza y retención de información

---

## 6. División del Dataset (Train/Test Split)

### Objetivo
Crear conjuntos de entrenamiento y prueba independientes para evaluar la capacidad de generalización del modelo.

### Funciones de PharmaToxAI
- **`pharmatoxai.splitting.random_split()`**: División aleatoria simple
- **`pharmatoxai.splitting.stratified_split()`**: División estratificada (mantiene distribución del target)
- **`pharmatoxai.splitting.scaffold_split()`**: División basada en scaffolds de Bemis-Murcko (más rigurosa)

### Qué método usar
- **Random split**: Solo para análisis exploratorio rápido
- **Stratified split**: Estándar para regresión y clasificación balanceada
- **Scaffold split**: **RECOMENDADO** para validación rigurosa (evita data leakage por similaridad estructural)

### Parámetros típicos
- `test_size=0.2`: 80% train, 20% test (estándar)
- `test_size=0.1-0.15`: Para datasets pequeños (<300 compuestos)
- `n_bins=10`: Número de bins para estratificación

### Qué revisar
- **Tamaño de conjuntos**: Train y test deben tener suficientes muestras
- **Distribución del target**: Verificar que sea similar en train y test
- **Solapamiento de scaffolds**: Con scaffold_split, verificar que no haya solapamiento

### Problemas comunes
- **Data leakage**: Moléculas muy similares en train y test inflan artificialmente el rendimiento
- **Test set no representativo**: Distribución del target muy diferente entre train y test
- **Test set demasiado pequeño**: <20-30 muestras hace la evaluación poco confiable

---

## 7. Entrenamiento del Modelo

### Objetivo
Ajustar un modelo de machine learning que aprenda la relación estructura-actividad a partir de los datos de entrenamiento.

### Funciones de PharmaToxAI
- **`pharmatoxai.training.train_model()`**: Entrenamiento básico con múltiples algoritmos
- **`pharmatoxai.training.train_qsar_model()`**: Entrenamiento avanzado con preprocesamiento automático
- **`pharmatoxai.training.grid_search_cv()`**: Búsqueda de hiperparámetros con validación cruzada
- **`pharmatoxai.training.cross_validate_model()`**: Validación cruzada

### Algoritmos disponibles
- **XGBoost** (`model_type='xgboost'`): Gradient boosting, muy potente, típicamente el mejor
- **Random Forest** (`model_type='random_forest'`): Robusto, buen baseline
- **LightGBM** (`model_type='lightgbm'`): Similar a XGBoost, más rápido
- **Lasso/Ridge** (`model_type='lasso'/'ridge'`): Modelos lineales, interpretables
- **SVR** (`model_type='svr'`): Support Vector Regression

### Recomendaciones
- **Empezar simple**: Random Forest con parámetros por defecto como baseline
- **Optimizar hiperparámetros**: Usar GridSearchCV con `tune=True`
- **Validación cruzada**: 5-10 folds para estimar performance real
- **Semilla aleatoria**: Siempre fijar `random_state=42` para reproducibilidad

### Parámetros importantes (XGBoost)
- `n_estimators`: Número de árboles (100-500)
- `max_depth`: Profundidad máxima (3-10)
- `learning_rate`: Tasa de aprendizaje (0.01-0.3)
- `subsample`: Fracción de muestras por árbol (0.8-1.0)

### Problemas comunes durante el entrenamiento
- **Tiempo excesivo**: Reducir grid search o usar menos datos
- **Errores numéricos**: Verificar NaN/Inf en descriptores
- **Convergencia lenta**: Ajustar learning_rate o max_iter

---

## 8. Evaluación del Modelo

### Objetivo
Cuantificar el rendimiento del modelo en el conjunto de prueba y determinar su capacidad de generalización.

### Funciones de PharmaToxAI
- **`pharmatoxai.evaluation.evaluate_model()`**: Evaluación completa con múltiples métricas
- **`pharmatoxai.evaluation.calculate_metrics()`**: Cálculo de métricas específicas
- **`pharmatoxai.evaluation.applicability_domain()`**: Análisis de dominio de aplicabilidad

### Métricas para Regresión
- **R² (Coefficient of Determination)**:
  - Mide la proporción de varianza explicada
  - Rango: (-∞, 1], óptimo = 1
  - **Interpretación**:
    - R² > 0.7: Excelente
    - R² 0.5-0.7: Bueno
    - R² 0.3-0.5: Moderado
    - R² < 0.3: Pobre
- **RMSE (Root Mean Square Error)**:
  - Error cuadrático medio en las mismas unidades del target
  - Menor es mejor
  - Sensible a outliers
- **MAE (Mean Absolute Error)**:
  - Error absoluto medio, más robusto que RMSE
  - Menor es mejor
- **CCC (Concordance Correlation Coefficient)**:
  - Mide concordancia entre predicho y observado
  - Rango: [-1, 1], óptimo = 1
  - Útil para comparar modelos

### Métricas para Clasificación
- **Accuracy**: Proporción de predicciones correctas (cuidado con clases desbalanceadas)
- **Precision**: Fracción de positivos predichos que son verdaderos positivos
- **Recall (Sensitivity)**: Fracción de positivos reales que fueron detectados
- **F1-Score**: Media armónica de Precision y Recall
- **AUC-ROC**: Área bajo la curva ROC, independiente del threshold
- **Confusion Matrix**: Matriz de confusión para análisis detallado

### Qué revisar
- **Performance train vs test**:
  - Train ≈ Test: Modelo bien ajustado
  - Train >> Test: **Sobreajuste (overfitting)**
  - Train ≈ Test pero ambos bajos: **Subajuste (underfitting)**
- **Gráficos importantes**:
  - **Predicted vs Observed**: Debe aproximarse a la diagonal
  - **Residuals plot**: Debe tener media 0 y varianza constante
  - **Williams plot**: Identifica outliers y compuestos fuera del dominio de aplicabilidad

### Problemas comunes y soluciones

#### Overfitting (Sobreajuste)
**Síntomas**:
- R² train muy alto (>0.95) pero R² test bajo (<0.5)
- Gran diferencia entre error en train y test
- Modelo memoriza en lugar de generalizar

**Causas**:
- Dataset muy pequeño
- Demasiados descriptores (curse of dimensionality)
- Modelo muy complejo (max_depth muy alto, sin regularización)
- Data leakage (moléculas similares en train y test)

**Soluciones**:
- Reducir complejidad del modelo (`max_depth`, `n_estimators`)
- Aumentar regularización (L1/L2 para modelos lineales, `min_child_weight` para XGBoost)
- Feature selection: eliminar descriptores redundantes
- Usar scaffold_split en lugar de random_split
- Aumentar el tamaño del dataset (si es posible)
- Cross-validation más rigurosa

#### Underfitting (Subajuste)
**Síntomas**:
- R² train y test bajos (<0.3-0.4)
- Predicciones muy centradas alrededor de la media
- Alto error tanto en train como en test

**Causas**:
- Modelo muy simple (lineal para relación no-lineal)
- Descriptores no informativos
- Target mal definido o muy ruidoso
- Hiperparámetros demasiado conservadores

**Soluciones**:
- Usar modelos más complejos (tree-based en lugar de lineales)
- Aumentar complejidad: mayor `max_depth`, más `n_estimators`
- Generar descriptores más informativos (fingerprints + descriptores 2D)
- Revisar la calidad del target (errores experimentales, outliers)
- Feature engineering: crear nuevos descriptores combinados
- Transformar el target si está muy sesgado (log, Box-Cox)

#### Data Leakage
**Síntomas**:
- Performance excepcionalmente alta en test (R² >0.95)
- Scaffold_split da resultados mucho peores que random_split

**Causas**:
- Moléculas muy similares en train y test
- No usar scaffold splitting
- Duplicados no eliminados
- Información del test filtrada al train (escalado conjunto, limpieza conjunta)

**Soluciones**:
- SIEMPRE usar scaffold_split para validación final
- Verificar solapamiento de scaffolds: `pharmatoxai.splitting.scaffold_overlap()`
- Limpiar/escalar train y test por separado
- Analizar similaridad Tanimoto entre train y test

#### Outliers Problemáticos
**Síntomas**:
- Algunos compuestos con errores de predicción muy altos
- Residuos no distribuidos normalmente
- Influencia desproporcionada en el modelo

**Identificación**:
- Williams plot: leverage > h* (umbral de leverage)
- Studentized residuals > 3 (outliers en Y)
- Z-score de descriptores > 3 (outliers en X)

**Soluciones**:
- Verificar errores experimentales en el dataset original
- Remover outliers extremos (con justificación científica)
- Usar modelos robustos (Random Forest, Huber loss)
- Analizar por qué son outliers (nueva química, errores de medición)

---

## 9. Dominio de Aplicabilidad (Applicability Domain)

### Objetivo
Determinar el rango de espacio químico donde el modelo es confiable. Predicciones fuera del dominio de aplicabilidad (OOD) no deben ser confiables.

### Funciones de PharmaToxAI
- **`pharmatoxai.evaluation.scale_train_test()`**: Escalar features para AD
- **`pharmatoxai.evaluation.calibrate_ad_thresholds()`**: Calcular umbrales de AD en train
- **`pharmatoxai.evaluation.applicability_domain_flags()`**: Detectar moléculas OOD en test
- **`pharmatoxai.evaluation.williams_plot()`**: Gráfico de Williams (leverage vs residuals)

### Métodos de AD
- **Hotelling T²**: Distancia global al espacio químico de entrenamiento
- **Mahalanobis Distance²**: Distancia considerando correlaciones
- **k-NN Distance**: Distancia promedio a los k vecinos más cercanos

### Interpretación
- Moléculas dentro del AD (low leverage, low residual): Predicciones confiables
- Moléculas fuera del AD (high leverage): Nueva química, predicción incierta
- Outliers (high residual): Errores grandes, revisar

### Qué reportar
- **Porcentaje de test set dentro del AD**: Típicamente >80-90%
- **Performance dentro vs fuera del AD**: R² y RMSE separados
- **Visualización**: Williams plot con zonas marcadas

### Problema común
- **AD demasiado restrictivo**: >30-40% de test OOD sugiere que el modelo tiene limitaciones de generalización

---

## 10. Interpretación y Reporte de Resultados

### Qué incluir en un reporte QSAR

#### 10.1 Descripción del Dataset
- Número de compuestos (train/test)
- Rango y distribución del target
- Diversidad química (scaffolds únicos, espacio químico)
- Método de splitting usado

#### 10.2 Preprocesamiento
- Método de curación de SMILES
- Número de duplicados eliminados
- Descriptores generados y seleccionados (número inicial/final)
- Método de limpieza aplicado

#### 10.3 Modelo
- Algoritmo seleccionado (XGBoost, Random Forest, etc.)
- Hiperparámetros óptimos (si se hizo tuning)
- Validación cruzada (k-fold CV)

#### 10.4 Performance
Tabla con métricas train/test:
```
           Train    Test
R²         0.85     0.72
RMSE       0.35     0.48
MAE        0.28     0.38
CCC        0.91     0.84
```

#### 10.5 Dominio de Aplicabilidad
- Porcentaje dentro del AD
- Performance dentro del AD vs fuera
- Williams plot

#### 10.6 Validación y Robustez
- Cross-validation scores (mean ± std)
- Comparación con otros modelos
- Análisis de residuos

#### 10.7 Limitaciones
- Rango de aplicabilidad (químico y biológico)
- Tamaño del dataset
- Scaffolds no representados
- Tipos de química donde el modelo falla

#### 10.8 Gráficos esenciales
- **Predicted vs Observed** (train y test)
- **Residuals plot**
- **Williams plot**
- **Feature importance** (para tree-based models)
- **Chemical space** (UMAP o PCA coloreado por actividad)

---

## 11. Mejores Prácticas y Recomendaciones

### Antes de empezar
1. **Definir claramente el objetivo**: ¿Regresión o clasificación? ¿Qué propiedad se modela?
2. **Verificar calidad de datos**: Revisar publicación original, métodos experimentales
3. **Documentar todo**: Mantener un notebook o script con el workflow completo

### Durante el modelado
4. **Usar scaffold_split** para validación rigurosa (no random_split)
5. **Empezar simple**: Baseline con Random Forest, luego optimizar
6. **Validación cruzada**: Siempre hacer CV para estimar performance real
7. **Reproducibilidad**: Fijar semillas aleatorias (`random_state=42`)
8. **Guardar todo**: Modelos, transformers, scalers, thresholds de AD

### Al evaluar
9. **No confiar solo en R²**: Revisar RMSE, MAE, gráficos de residuos
10. **Analizar dominio de aplicabilidad**: No todas las predicciones son confiables
11. **Comparar múltiples modelos**: XGBoost, Random Forest, Lasso
12. **Interpretar resultados**: Feature importance, descriptores clave

### Al reportar
13. **Ser transparente**: Reportar limitaciones y fallos
14. **Seguir estándares**: OECD principles, QMRF para reportes formales
15. **Incluir código**: Workflow reproducible (Jupyter notebook)

---

## 12. Checklist de Validación del Modelo

Antes de considerar el modelo como "listo", verificar:

- [ ] **Dataset curado correctamente** (SMILES estandarizados, duplicados eliminados)
- [ ] **Splitting apropiado** (scaffold_split usado para validación final)
- [ ] **Sin data leakage** (verificar solapamiento de scaffolds entre train/test)
- [ ] **Performance razonable** (R² test >0.5-0.6 para modelo útil)
- [ ] **No overfitting** (diferencia R² train-test <0.15-0.20)
- [ ] **Validación cruzada** (CV scores consistentes con test performance)
- [ ] **Dominio de aplicabilidad definido** (>80% de test dentro del AD)
- [ ] **Residuos analizados** (distribución normal, sin patrones sistemáticos)
- [ ] **Outliers identificados y explicados** (errores experimentales, nueva química)
- [ ] **Feature importance analizada** (descriptores clave identificados)
- [ ] **Comparación con baselines** (modelo supera predicciones simples como la media)
- [ ] **Reproducibilidad garantizada** (código, semillas, versiones de paquetes)
- [ ] **Documentación completa** (reporte con todos los puntos de la sección 10)

---

## 13. Recursos Adicionales

### Documentación de PharmaToxAI
- `README.md`: Visión general y quick start
- `OECD_QSAR_REPORTS.md`: Guía para reportes siguiendo principios OECD
- `docs/train_qsar_model_guide.md`: Documentación de funciones avanzadas

### Notebooks de ejemplo
- `notebooks/01_EDA_chemicalspace_targettransformation.ipynb`: EDA y análisis de espacio químico
- `notebooks/02_Cleaning_Splitting.ipynb`: Limpieza de descriptores y splitting
- `notebooks/03_Training_Evaluation.ipynb`: Entrenamiento y evaluación completa
- `notebooks/04_Inference_Deployment.ipynb`: Uso del modelo entrenado

### Literatura recomendada
- Tropsha, A. (2010). Best practices for QSAR model development, validation, and exploitation. *Molecular Informatics*, 29(6‐7), 476-488.
- Cherkasov, A., et al. (2014). QSAR modeling: where have you been? Where are you going to? *Journal of Medicinal Chemistry*, 57(12), 4977-5010.
- OECD principles for QSAR validation: https://www.oecd.org/chemicalsafety/risk-assessment/

---

## Conclusión

El desarrollo de modelos QSAR es un proceso iterativo que requiere balance entre complejidad y generalización. La clave del éxito está en:
- **Datos de calidad**: Curación rigurosa y dataset representativo
- **Validación rigurosa**: Scaffold splitting y dominio de aplicabilidad
- **Interpretación crítica**: No solo mirar métricas, entender qué está aprendiendo el modelo
- **Transparencia**: Reportar limitaciones y fallos junto con éxitos

PharmaToxAI proporciona las herramientas, pero el conocimiento químico y estadístico del usuario es fundamental para construir modelos confiables y útiles.
