# Guía para Elaborar Informes OECD QSAR

Esta guía describe cómo preparar informes de modelos QSAR siguiendo los principios de la OECD (Organisation for Economic Co-operation and Development) y el formato QMRF (QSAR Model Reporting Format) utilizando el framework PharmaToxAI.

## Contenido

1. [¿Qué son los Principios OECD QSAR?](#qué-son-los-principios-oecd-qsar)
2. [Formato QMRF](#formato-qmrf)
3. [Cómo Usar PharmaToxAI para Generar la Información](#cómo-usar-pharmatoxai-para-generar-la-información)
4. [Guía Paso a Paso por Secciones QMRF](#guía-paso-a-paso-por-secciones-qmrf)
5. [Plantilla de Informe](#plantilla-de-informe)
6. [Recursos Adicionales](#recursos-adicionales)

---

## ¿Qué son los Principios OECD QSAR?

Los **cinco principios OECD para validación de modelos QSAR** son:

1. **Endpoint definido**: La propiedad o actividad biológica predicha debe estar claramente definida
2. **Algoritmo inequívoco**: El método de modelado debe ser transparente y reproducible
3. **Dominio de aplicabilidad definido**: Los límites estructurales y fisicoquímicos del modelo deben estar especificados
4. **Medidas apropiadas de bondad de ajuste, robustez y predictividad**: Validación interna y externa del modelo
5. **Interpretación mecanística**: Justificación química/biológica del modelo cuando sea posible

Estos principios aseguran que los modelos QSAR sean **transparentes, reproducibles y científicamente válidos**.

---

## Formato QMRF

El **QSAR Model Reporting Format (QMRF)** es una plantilla estandarizada desarrollada por la OECD para documentar modelos QSAR. Se estructura en las siguientes secciones principales:

### Estructura del QMRF

#### **1. INFORMACIÓN GENERAL DEL QSAR**
- 1.1 Identificador del modelo
- 1.2 Fecha de creación
- 1.3 Autores y contacto
- 1.4 Software utilizado
- 1.5 Referencias bibliográficas

#### **2. ENDPOINT**
- 2.1 Endpoint modelado
- 2.2 Especie y condiciones experimentales
- 2.3 Protocolo experimental
- 2.4 Unidades de medida
- 2.5 Método de transformación de datos

#### **3. ALGORITMO**
- 3.1 Tipo de modelo (regresión, clasificación)
- 3.2 Algoritmo de aprendizaje automático
- 3.3 Descriptores moleculares utilizados
- 3.4 Selección de descriptores
- 3.5 Algoritmo de entrenamiento

#### **4. DATOS DE ENTRENAMIENTO**
- 4.1 Fuente de datos
- 4.2 Número de moléculas
- 4.3 Rango de valores del endpoint
- 4.4 Estandarización de SMILES
- 4.5 Tratamiento de duplicados
- 4.6 Tratamiento de valores atípicos

#### **5. VALIDACIÓN**
- 5.1 Estrategia de división (train/test)
- 5.2 Validación cruzada
- 5.3 Métricas de entrenamiento (R², RMSE, MAE)
- 5.4 Métricas de test (R², RMSE, MAE, CCC)
- 5.5 Análisis de residuos

#### **6. DOMINIO DE APLICABILIDAD**
- 6.1 Método de definición del dominio
- 6.2 Umbrales de aplicabilidad
- 6.3 Cobertura del espacio químico
- 6.4 Distancia de Mahalanobis / Hotelling T²

#### **7. INTERPRETACIÓN MECANÍSTICA**
- 7.1 Descriptores más importantes
- 7.2 Interpretación química
- 7.3 Alertas estructurales

#### **8. OTROS DATOS**
- 8.1 Disponibilidad del modelo
- 8.2 Limitaciones conocidas
- 8.3 Comentarios adicionales

---

## Cómo Usar PharmaToxAI para Generar la Información

PharmaToxAI proporciona todas las herramientas necesarias para generar la información requerida en un informe QMRF. A continuación se presenta un **workflow completo** que genera la información necesaria:

### Workflow General

```python
import pandas as pd
from pharmatoxai.load_data import load_data
from pharmatoxai.standardize import stdsmi
from pharmatoxai.dataset_info import describe_dataset
from pharmatoxai.fingerprints import generate_fingerprints_dataframe
from pharmatoxai.descriptors import calculate_descriptors_df
from pharmatoxai.preprocessing import clean_descriptors
from pharmatoxai.cleaning import outlier_detection
from pharmatoxai.splitting import stratified_split, scaffold_split
from pharmatoxai.training import train_model, cross_validate
from pharmatoxai.evaluation import evaluate_model, scale_train_test
from pharmatoxai.evaluation import calibrate_ad_thresholds, applicability_domain_flags
from pharmatoxai.eda import inspect_variables, correlation_matrix
from pharmatoxai.alerts import calculate_alerts

# ============================================
# PASO 1: CARGAR Y CURAR DATOS
# ============================================
# Carga de datos (Sección 4.1)
df = load_data('your_dataset.csv')

# Estandarización de SMILES (Sección 4.4)
df_clean = stdsmi(
    df, 
    smiles_col='SMILES', 
    keep_stereo=True, 
    tautomers=True,
    dedup_strategy='mean'  # Tratamiento de duplicados (Sección 4.5)
)

# Descripción del dataset (Secciones 4.2, 4.3)
dataset_stats = describe_dataset(df_clean, target_col='Activity')
print(f"Número de moléculas: {len(df_clean)}")
print(f"Rango de actividad: {df_clean['Activity'].min()} - {df_clean['Activity'].max()}")
print(f"Media: {df_clean['Activity'].mean():.3f}")
print(f"Desviación estándar: {df_clean['Activity'].std():.3f}")

# ============================================
# PASO 2: GENERACIÓN DE DESCRIPTORES
# ============================================
# Descriptores (Sección 3.3)
# Opción A: Fingerprints moleculares
df_fp = generate_fingerprints_dataframe(
    df_clean,
    smiles_col='SMILES_clean',
    radius=2,
    n_bits=2048,
    type='morgan'
)

# Opción B: Descriptores 2D fisicoquímicos
df_desc = calculate_descriptors_df(
    df_clean,
    smiles_col='SMILES_clean'
)

# Combinar si es necesario
df_features = pd.concat([df_fp, df_desc], axis=1)

# ============================================
# PASO 3: LIMPIEZA DE DESCRIPTORES
# ============================================
# Selección de características (Sección 3.4)
feature_cols = [col for col in df_features.columns 
                if col.startswith('MorganFP_') or col.startswith('Desc_')]
X = df_features[feature_cols]
y = df_features['Activity']

# Limpieza de descriptores
X_clean = clean_descriptors(
    X,
    var_threshold=0.01,      # Eliminar baja varianza
    corr_threshold=0.95,     # Eliminar alta correlación
    vif_threshold=10.0       # Eliminar multicolinealidad
)

# Detección de outliers (Sección 4.6)
X_filtered, y_filtered, inlier_mask = outlier_detection(
    X_clean, y, 
    contamination=0.05,
    random_state=42
)

# Actualizar dataframe con datos limpios
df_filtered = df_features[inlier_mask].copy()
print(f"Moléculas después de filtrar outliers: {len(df_filtered)}")

# ============================================
# PASO 4: DIVISIÓN DE DATOS
# ============================================
# División estratificada o por scaffold (Sección 5.1)
train_idx, test_idx, train_df, test_df = stratified_split(
    df_filtered,
    target_col='Activity',
    test_size=0.2,
    n_bins=10,
    random_state=42
)

# Preparar X e y para entrenamiento
X_train = train_df[X_clean.columns]
y_train = train_df['Activity']
X_test = test_df[X_clean.columns]
y_test = test_df['Activity']

print(f"Conjunto de entrenamiento: {len(train_df)} moléculas")
print(f"Conjunto de test: {len(test_df)} moléculas")

# ============================================
# PASO 5: ENTRENAMIENTO DEL MODELO
# ============================================
# Entrenamiento (Sección 3.5)
model = train_model(
    X_train, 
    y_train,
    model_type='xgboost',  # O 'random_forest', 'lightgbm', etc.
    random_state=42,
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1
)

# ============================================
# PASO 6: VALIDACIÓN CRUZADA
# ============================================
# Validación cruzada (Sección 5.2)
cv_results = cross_validate(
    X_train, 
    y_train,
    model_type='xgboost',
    cv=5,
    random_state=42
)

print(f"CV R² medio: {cv_results['R2_mean']:.3f} ± {cv_results['R2_std']:.3f}")
print(f"CV RMSE medio: {cv_results['RMSE_mean']:.3f} ± {cv_results['RMSE_std']:.3f}")

# ============================================
# PASO 7: EVALUACIÓN EN TEST
# ============================================
# Evaluación (Secciones 5.3, 5.4)
metrics_train = evaluate_model(model, X_train, y_train)
metrics_test = evaluate_model(model, X_test, y_test)

print("=== Métricas de Entrenamiento ===")
print(f"R²: {metrics_train['R2']:.3f}")
print(f"RMSE: {metrics_train['RMSE']:.3f}")
print(f"MAE: {metrics_train['MAE']:.3f}")

print("\n=== Métricas de Test ===")
print(f"R²: {metrics_test['R2']:.3f}")
print(f"RMSE: {metrics_test['RMSE']:.3f}")
print(f"MAE: {metrics_test['MAE']:.3f}")
print(f"CCC: {metrics_test['CCC']:.3f}")

# ============================================
# PASO 8: DOMINIO DE APLICABILIDAD
# ============================================
# Escalar datos (necesario para AD)
Z_train, Z_test, scaler = scale_train_test(X_train, X_test)

# Calibrar umbrales (Sección 6.1, 6.2)
thresholds = calibrate_ad_thresholds(
    Z_train, 
    alpha=0.975,  # 97.5% de confianza
    k=5           # 5 vecinos más cercanos
)

print("\n=== Umbrales de Aplicabilidad ===")
print(f"Hotelling T²: {thresholds['T2']:.3f}")
print(f"Mahalanobis D²: {thresholds['MD2']:.3f}")
print(f"k-NN distancia: {thresholds['kNN']:.3f}")

# Evaluar AD en test set
ad_flags = applicability_domain_flags(Z_train, Z_test, thresholds, k=5)
ad_flags['AD_violations'] = ad_flags[['T2_flag', 'MD2_flag', 'kNN_flag']].sum(axis=1)
ad_flags['OOD'] = ad_flags['AD_violations'] >= 2

coverage = (1 - ad_flags['OOD'].mean()) * 100
print(f"\nCobertura del dominio en test: {coverage:.1f}%")
print(f"Moléculas fuera del dominio: {ad_flags['OOD'].sum()}")

# ============================================
# PASO 9: INTERPRETACIÓN
# ============================================
# Importancia de características (Sección 7.1)
if hasattr(model, 'feature_importances_'):
    importances = pd.DataFrame({
        'Feature': X_clean.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\n=== Top 10 Características Más Importantes ===")
    print(importances.head(10))

# Alertas estructurales (Sección 7.3)
# Ejemplo para algunas moléculas
alerts_list = []
for idx, row in df_filtered.head(10).iterrows():
    smiles = row['SMILES_clean']
    alerts = calculate_alerts(smiles)
    alerts_list.append(alerts)

alerts_df = pd.DataFrame(alerts_list)
print("\n=== Resumen de Alertas Estructurales ===")
print(alerts_df.describe())
```

---

## Guía Paso a Paso por Secciones QMRF

Esta sección mapea cada componente del QMRF con las salidas de PharmaToxAI:

### **Sección 1: INFORMACIÓN GENERAL**

**1.1 Identificador del modelo**
- Ejemplo: `PharmaToxAI_Solubility_v1.0`
- Debe ser único e informativo

**1.2 Fecha de creación**
- Registrar la fecha de generación del modelo

**1.3 Autores y contacto**
- Información del autor principal y colaboradores
- Email de contacto

**1.4 Software utilizado**
```
- Python 3.8+
- PharmaToxAI v1.0
- RDKit 2023.3.1
- scikit-learn 1.3.0
- XGBoost 2.0.0 (o el algoritmo utilizado)
```

**1.5 Referencias**
- Artículos científicos relacionados con el endpoint
- Publicaciones del modelo si existen

---

### **Sección 2: ENDPOINT**

**2.1 Endpoint modelado**
```python
# Ejemplo: Solubilidad acuosa
endpoint = "Solubilidad acuosa (log S)"
```

**2.2 Especie y condiciones**
```
- Especie: No aplica (propiedad fisicoquímica)
- Temperatura: 25°C
- pH: 7.4
```

**2.3 Protocolo experimental**
- Describir el método experimental (e.g., HPLC, shake-flask)

**2.4 Unidades**
```python
units = "log(mol/L)"
```

**2.5 Transformación de datos**
```python
# Si se aplicó transformación logarítmica
transformation = "log10(valor_experimental)"
```

---

### **Sección 3: ALGORITMO**

**3.1 Tipo de modelo**
```python
model_type = "Regresión"  # O "Clasificación"
```

**3.2 Algoritmo**
```python
# Información del modelo entrenado
algorithm = "XGBoost Regressor"
parameters = {
    'n_estimators': 200,
    'max_depth': 5,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8
}
```

**3.3 Descriptores moleculares**
```python
# Documentar los descriptores utilizados
descriptors_used = {
    'Tipo': 'Morgan Fingerprints + Descriptores 2D',
    'Morgan_radius': 2,
    'Morgan_bits': 2048,
    'Descriptores_2D': [
        'MolWeight', 'LogP', 'TPSA', 'NumHDonors', 'NumHAcceptors',
        'NumRotatableBonds', 'NumAromaticRings', 'FractionCsp3'
    ]
}
```

**3.4 Selección de características**
```python
feature_selection = {
    'Método': 'Limpieza de descriptores',
    'Varianza_mínima': 0.01,
    'Correlación_máxima': 0.95,
    'VIF_máximo': 10.0,
    'N_características_iniciales': len(X),
    'N_características_finales': len(X_clean.columns)
}
```

**3.5 Algoritmo de entrenamiento**
```python
training_info = {
    'Software': 'XGBoost 2.0.0',
    'Optimización': 'GridSearchCV con validación cruzada 5-fold',
    'Función_pérdida': 'squared_error',
    'Random_state': 42
}
```

---

### **Sección 4: DATOS DE ENTRENAMIENTO**

**4.1 Fuente de datos**
```python
data_source = {
    'Base_de_datos': 'ChEMBL 30',
    'Publicación': 'DOI: 10.xxxx/xxxxx',
    'Fecha_descarga': '2024-01-15'
}
```

**4.2 Número de moléculas**
```python
# Usar salidas del workflow
n_molecules = {
    'Inicial': len(df),
    'Después_estandarización': len(df_clean),
    'Después_filtrado': len(df_filtered),
    'Conjunto_entrenamiento': len(train_df),
    'Conjunto_test': len(test_df)
}
```

**4.3 Rango de valores**
```python
# Estadísticas del endpoint
endpoint_stats = {
    'Mínimo': df_filtered['Activity'].min(),
    'Máximo': df_filtered['Activity'].max(),
    'Media': df_filtered['Activity'].mean(),
    'Mediana': df_filtered['Activity'].median(),
    'Desviación_estándar': df_filtered['Activity'].std()
}
```

**4.4 Estandarización de SMILES**
```python
standardization = {
    'Software': 'RDKit 2023.3.1',
    'Función': 'pharmatoxai.standardize.stdsmi',
    'Opciones': {
        'Desconexión_metales': True,
        'Selección_fragmento_mayor': True,
        'Normalización_grupos': True,
        'Tautómeros_canónicos': True,
        'Preservar_estereoquímica': True
    }
}
```

**4.5 Tratamiento de duplicados**
```python
duplicate_handling = {
    'Método': 'Promedio de valores',
    'Estrategia': 'mean',
    'N_duplicados_encontrados': len(df) - len(df_clean)
}
```

**4.6 Tratamiento de outliers**
```python
outlier_info = {
    'Método': 'Isolation Forest',
    'Contaminación': 0.05,
    'N_outliers_removidos': inlier_mask.sum() - len(df_filtered)
}
```

---

### **Sección 5: VALIDACIÓN**

**5.1 Estrategia de división**
```python
splitting_strategy = {
    'Método': 'Stratified Split',
    'Test_size': 0.2,
    'N_bins': 10,
    'Random_state': 42,
    'Justificación': 'División estratificada para mantener distribución del endpoint'
}

# O si se usó scaffold split:
splitting_strategy = {
    'Método': 'Scaffold Split',
    'Test_size': 0.2,
    'Justificación': 'División por scaffold molecular para evaluar extrapolación estructural'
}
```

**5.2 Validación cruzada**
```python
# Usar resultados de cv_results
cross_validation = {
    'Método': '5-fold Cross-Validation',
    'R²_medio': cv_results['R2_mean'],
    'R²_std': cv_results['R2_std'],
    'RMSE_medio': cv_results['RMSE_mean'],
    'RMSE_std': cv_results['RMSE_std']
}
```

**5.3 Métricas de entrenamiento**
```python
# Usar resultados de metrics_train
training_metrics = {
    'R²': metrics_train['R2'],
    'RMSE': metrics_train['RMSE'],
    'MAE': metrics_train['MAE'],
    'Pearson_r': metrics_train['PearsonR']
}
```

**5.4 Métricas de test**
```python
# Usar resultados de metrics_test
test_metrics = {
    'R²': metrics_test['R2'],
    'RMSE': metrics_test['RMSE'],
    'MAE': metrics_test['MAE'],
    'CCC': metrics_test['CCC'],
    'Pearson_r': metrics_test['PearsonR'],
    'Spearman_rho': metrics_test.get('SpearmanRho', None)
}
```

**5.5 Análisis de residuos**
```python
import matplotlib.pyplot as plt
import numpy as np

# Calcular residuos
y_pred_test = model.predict(X_test)
residuals = y_test - y_pred_test

# Estadísticas de residuos
residual_stats = {
    'Media_residuos': np.mean(residuals),
    'Std_residuos': np.std(residuals),
    'Residuos_normales': 'Verificar con test de normalidad'
}

# Gráfico de residuos
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(y_pred_test, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Valores predichos')
plt.ylabel('Residuos')
plt.title('Gráfico de Residuos')

plt.subplot(1, 2, 2)
plt.hist(residuals, bins=30)
plt.xlabel('Residuos')
plt.ylabel('Frecuencia')
plt.title('Distribución de Residuos')
plt.tight_layout()
plt.savefig('residual_analysis.png', dpi=300)
```

---

### **Sección 6: DOMINIO DE APLICABILIDAD**

**6.1 Método de definición**
```python
ad_method = {
    'Métodos': ['Hotelling T²', 'Mahalanobis Distance', 'k-NN Distance'],
    'Software': 'pharmatoxai.evaluation',
    'Justificación': 'Enfoque multi-criterio para robustez'
}
```

**6.2 Umbrales de aplicabilidad**
```python
# Usar resultados de thresholds
applicability_thresholds = {
    'Hotelling_T2': thresholds['T2'],
    'Mahalanobis_D2': thresholds['MD2'],
    'kNN_distance': thresholds['kNN'],
    'Nivel_confianza': '97.5%',
    'k_vecinos': 5
}
```

**6.3 Cobertura del espacio químico**
```python
# Usar resultados de ad_flags
chemical_space_coverage = {
    'Cobertura_test': f"{coverage:.1f}%",
    'Moléculas_dentro_AD': (~ad_flags['OOD']).sum(),
    'Moléculas_fuera_AD': ad_flags['OOD'].sum(),
    'Criterio_OOD': '2 o más violaciones de AD'
}
```

**6.4 Evaluación de similitud**
```python
# Análisis adicional de similitud estructural
from pharmatoxai.eda import chemical_space_embedding

# Generar embedding UMAP
embedding = chemical_space_embedding(
    X_train, 
    method='umap', 
    metric='jaccard'
)

# Visualizar cobertura química
plt.figure(figsize=(8, 6))
plt.scatter(embedding['Dim1'], embedding['Dim2'], alpha=0.5, s=10)
plt.xlabel('UMAP Dim 1')
plt.ylabel('UMAP Dim 2')
plt.title('Espacio Químico del Conjunto de Entrenamiento')
plt.savefig('chemical_space.png', dpi=300)
```

---

### **Sección 7: INTERPRETACIÓN MECANÍSTICA**

**7.1 Descriptores más importantes**
```python
# Si el modelo tiene feature_importances_
if hasattr(model, 'feature_importances_'):
    top_features = importances.head(20)
    
    plt.figure(figsize=(10, 8))
    plt.barh(top_features['Feature'], top_features['Importance'])
    plt.xlabel('Importancia')
    plt.title('Top 20 Características Más Importantes')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
```

**7.2 Interpretación química**
```
# Ejemplo de interpretación
interpretation = """
Los descriptores más importantes para predecir la solubilidad son:
1. LogP (coef. negativo): Mayor lipofilia reduce la solubilidad acuosa
2. TPSA (coef. positivo): Mayor área polar aumenta la solubilidad
3. NumHDonors/NumHAcceptors: Puentes de hidrógeno favorecen la solubilidad
4. MolWeight (coef. negativo): Moléculas más grandes son menos solubles

Estos hallazgos son consistentes con los principios fisicoquímicos conocidos
y las reglas de Lipinski para solubilidad.
"""
```

**7.3 Alertas estructurales**
```python
# Análisis de alertas en el conjunto de datos
from pharmatoxai.alerts import calculate_alerts

# Calcular alertas para todo el dataset
all_alerts = []
for smiles in df_filtered['SMILES_clean']:
    alerts = calculate_alerts(smiles)
    all_alerts.append(alerts)

alerts_summary = pd.DataFrame(all_alerts)

# Frecuencia de alertas
alert_frequency = {
    'Violaciones_Lipinski': alerts_summary['LipinskiViolations'].mean(),
    'Violaciones_Veber': alerts_summary['VeberViolations'].mean(),
    'Michael_Acceptors': alerts_summary['MichaelAcceptor'].mean(),
    'Epoxides': alerts_summary['Epoxide'].mean()
}

print("=== Frecuencia de Alertas Estructurales ===")
for alert, freq in alert_frequency.items():
    print(f"{alert}: {freq*100:.1f}%")
```

---

### **Sección 8: OTROS DATOS**

**8.1 Disponibilidad del modelo**
```python
# Guardar el modelo
import pickle

model_file = 'model_xgboost_solubility_v1.pkl'
with open(model_file, 'wb') as f:
    pickle.dump(model, f)

scaler_file = 'scaler_solubility_v1.pkl'
with open(scaler_file, 'wb') as f:
    pickle.dump(scaler, f)

availability = {
    'Modelo_disponible': 'Sí',
    'Formato': 'pickle',
    'Archivo': model_file,
    'Scaler': scaler_file,
    'Contacto': 'email@example.com'
}
```

**8.2 Limitaciones conocidas**
```
limitations = """
1. El modelo fue entrenado con datos de moléculas orgánicas pequeñas (MW < 600 Da)
2. No incluye sales inorgánicas ni complejos organometálicos
3. Dominio de aplicabilidad limitado a químicas representadas en ChEMBL
4. Predicciones fuera del rango de entrenamiento deben interpretarse con cautela
5. No considera efectos de temperatura diferentes a 25°C
"""
```

**8.3 Comentarios adicionales**
```
comments = """
- El modelo muestra buen desempeño en validación externa (R² = 0.85)
- Se recomienda verificar el dominio de aplicabilidad antes de usar predicciones
- Para moléculas con alertas estructurales, validar experimentalmente
- El modelo puede actualizarse cuando haya nuevos datos disponibles
"""
```

---

## Plantilla de Informe

A continuación se presenta una **plantilla completa** en formato Markdown que puedes copiar y completar:

```markdown
# QSAR Model Report (QMRF)

---

## 1. INFORMACIÓN GENERAL DEL QSAR

### 1.1 Identificador del Modelo
[Nombre_único_del_modelo_v1.0]

### 1.2 Fecha de Creación
[YYYY-MM-DD]

### 1.3 Autores y Contacto
- **Autor principal**: [Nombre]
- **Institución**: [Universidad/Empresa]
- **Email**: [email@example.com]
- **Colaboradores**: [Nombres]

### 1.4 Software Utilizado
- Python 3.8+
- PharmaToxAI v1.0
- RDKit 2023.3.1
- scikit-learn 1.3.0
- XGBoost 2.0.0

### 1.5 Referencias Bibliográficas
1. [Referencia 1]
2. [Referencia 2]

---

## 2. ENDPOINT

### 2.1 Endpoint Modelado
[Describir el endpoint, e.g., "Solubilidad acuosa"]

### 2.2 Especie y Condiciones Experimentales
- **Especie**: [N/A para propiedades fisicoquímicas, o especie biológica]
- **Temperatura**: [25°C]
- **pH**: [7.4]
- **Otras condiciones**: [...]

### 2.3 Protocolo Experimental
[Describir el método experimental utilizado para medir el endpoint]

### 2.4 Unidades de Medida
[log(mol/L), µM, %, etc.]

### 2.5 Transformación de Datos
[Describir cualquier transformación aplicada, e.g., log10]

---

## 3. ALGORITMO

### 3.1 Tipo de Modelo
[Regresión / Clasificación]

### 3.2 Algoritmo de Aprendizaje Automático
**Algoritmo**: [XGBoost Regressor]

**Hiperparámetros**:
- n_estimators: [200]
- max_depth: [5]
- learning_rate: [0.1]
- subsample: [0.8]
- colsample_bytree: [0.8]
- random_state: [42]

### 3.3 Descriptores Moleculares Utilizados
**Tipo de descriptores**: [Morgan Fingerprints + Descriptores 2D]

**Configuración**:
- Morgan radius: [2]
- Morgan n_bits: [2048]
- Descriptores 2D: [MolWeight, LogP, TPSA, NumHDonors, NumHAcceptors, ...]

### 3.4 Selección de Características
**Método**: [Limpieza de descriptores (pharmatoxai.preprocessing)]

**Criterios**:
- Varianza mínima: [0.01]
- Correlación máxima: [0.95]
- VIF máximo: [10.0]

**Resultado**:
- Características iniciales: [2048 + 20 = 2068]
- Características finales: [850]

### 3.5 Algoritmo de Entrenamiento
**Software**: [XGBoost 2.0.0]
**Optimización**: [GridSearchCV con CV 5-fold]
**Función de pérdida**: [squared_error]
**Random state**: [42]

---

## 4. DATOS DE ENTRENAMIENTO

### 4.1 Fuente de Datos
- **Base de datos**: [ChEMBL 30 / PubChem / Literatura]
- **Publicación**: [DOI o referencia]
- **Fecha de descarga**: [YYYY-MM-DD]

### 4.2 Número de Moléculas
- Inicial: [1500]
- Después de estandarización: [1480]
- Después de filtrado de outliers: [1406]
- Conjunto de entrenamiento: [1125]
- Conjunto de test: [281]

### 4.3 Rango de Valores del Endpoint
- **Mínimo**: [-8.5]
- **Máximo**: [1.2]
- **Media**: [-3.4]
- **Mediana**: [-3.2]
- **Desviación estándar**: [1.8]

### 4.4 Estandarización de SMILES
**Software**: RDKit 2023.3.1
**Función**: `pharmatoxai.standardize.stdsmi`

**Operaciones aplicadas**:
- Desconexión de metales: Sí
- Selección del fragmento más grande: Sí
- Normalización de grupos funcionales: Sí
- Canonicalización de tautómeros: Sí
- Preservación de estereoquímica: Sí

### 4.5 Tratamiento de Duplicados
**Estrategia**: Promedio de valores (mean)
**Número de duplicados encontrados**: [20]

### 4.6 Tratamiento de Valores Atípicos
**Método**: Isolation Forest
**Contaminación**: [0.05]
**Outliers removidos**: [74]

---

## 5. VALIDACIÓN

### 5.1 Estrategia de División de Datos
**Método**: [Stratified Split / Scaffold Split]
**Test size**: [20%]
**Random state**: [42]

**Para Stratified Split**:
- Número de bins: [10]

**Justificación**: [La división estratificada asegura que ambos conjuntos tengan distribuciones similares del endpoint]

### 5.2 Validación Cruzada
**Método**: 5-Fold Cross-Validation

**Resultados**:
- R² medio: [0.82 ± 0.04]
- RMSE medio: [0.75 ± 0.08]
- MAE medio: [0.58 ± 0.05]

### 5.3 Métricas de Entrenamiento
| Métrica | Valor |
|---------|-------|
| R² | [0.88] |
| RMSE | [0.62] |
| MAE | [0.48] |
| Pearson r | [0.94] |

### 5.4 Métricas de Test
| Métrica | Valor |
|---------|-------|
| R² | [0.85] |
| RMSE | [0.69] |
| MAE | [0.53] |
| CCC | [0.91] |
| Pearson r | [0.92] |
| Spearman ρ | [0.90] |

### 5.5 Análisis de Residuos
- **Media de residuos**: [0.02]
- **Desviación estándar de residuos**: [0.68]
- **Normalidad**: [Verificado con test de Shapiro-Wilk, p > 0.05]
- **Gráficos**: Ver `residual_analysis.png`

---

## 6. DOMINIO DE APLICABILIDAD

### 6.1 Método de Definición del Dominio
**Métodos utilizados**:
1. Hotelling T²
2. Mahalanobis Distance (D²)
3. k-NN Distance

**Software**: `pharmatoxai.evaluation`

**Justificación**: Enfoque multi-criterio para mayor robustez en la evaluación del dominio de aplicabilidad.

### 6.2 Umbrales de Aplicabilidad
| Método | Umbral | Nivel de confianza |
|--------|--------|-------------------|
| Hotelling T² | [12.5] | 97.5% |
| Mahalanobis D² | [8.3] | 97.5% |
| k-NN Distance | [2.1] | 97.5% |

**k vecinos**: [5]

### 6.3 Cobertura del Espacio Químico
**Cobertura en conjunto de test**: [94.3%]
- Moléculas dentro del AD: [265]
- Moléculas fuera del AD: [16]

**Criterio para OOD**: [2 o más violaciones de AD]

### 6.4 Visualización del Espacio Químico
Ver archivo: `chemical_space.png`

**Interpretación**: [El conjunto de entrenamiento cubre adecuadamente el espacio químico de interés, con buena distribución de diversidad estructural]

---

## 7. INTERPRETACIÓN MECANÍSTICA

### 7.1 Descriptores Más Importantes
**Top 10 características** (ver `feature_importance.png`):

| Rank | Descriptor | Importancia | Interpretación |
|------|-----------|-------------|----------------|
| 1 | LogP | [0.18] | [Lipofilia - inversamente proporcional a solubilidad] |
| 2 | TPSA | [0.12] | [Área polar - favorece solubilidad] |
| 3 | NumHDonors | [0.09] | [Puentes de H - favorece solubilidad] |
| 4 | MolWeight | [0.08] | [Tamaño molecular - reduce solubilidad] |
| 5 | NumHAcceptors | [0.07] | [Puentes de H - favorece solubilidad] |
| ... | ... | ... | ... |

### 7.2 Interpretación Química
[Escribir interpretación detallada de los resultados desde una perspectiva química/biológica. Explicar cómo los descriptores se relacionan con el endpoint y si los hallazgos son consistentes con el conocimiento previo.]

**Ejemplo**:
Los resultados indican que la solubilidad acuosa está principalmente determinada por:
1. **Balance hidrofílico-lipofílico**: LogP muestra correlación negativa, indicando que moléculas más lipofílicas son menos solubles en agua
2. **Interacciones polares**: TPSA y número de donadores/aceptores de puentes de hidrógeno favorecen la solubilidad
3. **Tamaño molecular**: El peso molecular está inversamente correlacionado con la solubilidad

Estos hallazgos son consistentes con los principios fisicoquímicos establecidos y las reglas de Lipinski.

### 7.3 Alertas Estructurales
**Frecuencia de alertas en el dataset**:

| Alerta | Frecuencia (%) |
|--------|----------------|
| Violaciones Lipinski | [15.2] |
| Violaciones Veber | [8.7] |
| Michael Acceptors | [3.4] |
| Epóxidos | [1.2] |
| Halógenos alquílicos | [2.8] |

**Interpretación**: [Bajo porcentaje de alertas estructurales indica un dataset de alta calidad. Se recomienda precaución con predicciones para moléculas que contengan warheads covalentes.]

---

## 8. OTROS DATOS

### 8.1 Disponibilidad del Modelo
- **Modelo disponible**: Sí
- **Formato**: pickle
- **Archivos**:
  - Modelo: `model_xgboost_solubility_v1.pkl`
  - Scaler: `scaler_solubility_v1.pkl`
  - Lista de características: `features_list.txt`
- **Contacto para solicitud**: [email@example.com]

### 8.2 Limitaciones Conocidas
1. El modelo fue entrenado con moléculas orgánicas pequeñas (MW < 600 Da)
2. No incluye sales inorgánicas ni complejos organometálicos
3. Dominio de aplicabilidad limitado a químicas representadas en ChEMBL
4. Predicciones fuera del rango de entrenamiento [-8.5, 1.2] deben interpretarse con cautela
5. No considera efectos de temperatura diferentes a 25°C
6. No incluye efectos de pH en forma ionizada

### 8.3 Comentarios Adicionales
- El modelo muestra buen desempeño en validación externa (R² = 0.85, CCC = 0.91)
- Se recomienda **verificar el dominio de aplicabilidad** antes de confiar en las predicciones
- Para moléculas con alertas estructurales, se recomienda validación experimental
- El modelo puede actualizarse periódicamente cuando haya nuevos datos disponibles
- Código reproducible disponible en: [repositorio GitHub]

---

## 9. ANEXOS

### 9.1 Código Reproducible
[Incluir o referenciar el script completo utilizado para entrenar el modelo]

### 9.2 Figuras
- Figura 1: Gráfico de residuos
- Figura 2: Valores observados vs. predichos
- Figura 3: Importancia de características
- Figura 4: Espacio químico (UMAP)
- Figura 5: Cobertura del dominio de aplicabilidad

### 9.3 Tablas Suplementarias
- Tabla S1: Lista completa de descriptores utilizados
- Tabla S2: Hiperparámetros evaluados en GridSearch
- Tabla S3: Estadísticas detalladas de validación cruzada

---

**Fecha del informe**: [YYYY-MM-DD]
**Versión**: 1.0
```

---

## Recursos Adicionales

### Documentación Oficial OECD

1. **OECD QSAR Toolbox**: https://www.oecd.org/chemicalsafety/risk-assessment/oecd-qsar-toolbox.htm
2. **QMRF Template**: https://www.oecd.org/chemicalsafety/risk-assessment/qsar-model-reporting-format.htm
3. **Guidance Document on the Validation of (Q)SAR Models** (OECD Series on Testing and Assessment No. 69)

### Software para QMRF

- **QMRF Editor**: Herramienta oficial de la OECD para crear archivos QMRF en formato XML
- **JRC QSAR Model Database**: Base de datos de modelos QSAR validados

### Literatura Recomendada

1. **Tropsha, A. (2010)** - "Best Practices for QSAR Model Development, Validation, and Exploitation"
2. **Worth, A.P. et al. (2007)** - "The Role of the European Chemicals Bureau in Promoting the Regulatory Use of (Q)SAR Methods"
3. **Netzeva, T.I. et al. (2005)** - "Current Status of Methods for Defining the Applicability Domain of (Quantitative) Structure-Activity Relationships"

### Checklist Final

Antes de finalizar tu informe QMRF, verifica que has incluido:

- [ ] Información completa del modelo (nombre, versión, fecha, autores)
- [ ] Descripción detallada del endpoint y condiciones experimentales
- [ ] Especificación del algoritmo y parámetros utilizados
- [ ] Lista completa de descriptores moleculares
- [ ] Estadísticas del conjunto de datos (n, rango, distribución)
- [ ] Descripción del proceso de estandarización de SMILES
- [ ] Estrategia de división train/test justificada
- [ ] Métricas de validación interna (CV) y externa (test)
- [ ] Definición clara del dominio de aplicabilidad
- [ ] Umbrales de AD con nivel de confianza
- [ ] Interpretación mecanística de los descriptores importantes
- [ ] Análisis de alertas estructurales
- [ ] Limitaciones conocidas del modelo
- [ ] Información de disponibilidad del modelo
- [ ] Figuras de soporte (residuos, obs vs pred, importancia)
- [ ] Código reproducible o referencia al mismo

---

## Conclusión

Este documento proporciona una guía completa para preparar informes QSAR según los estándares de la OECD utilizando el framework PharmaToxAI. La combinación de las herramientas de PharmaToxAI con la estructura QMRF permite crear documentación científica rigurosa, transparente y reproducible.

**Recuerda**: Un informe QMRF de alta calidad no solo cumple con requisitos regulatorios, sino que también promueve la confianza en los modelos computacionales y facilita su adopción en la toma de decisiones científicas y regulatorias.

Para preguntas o soporte adicional, consulta la documentación de PharmaToxAI en: https://github.com/juanjosecas/PharmaToxAI
