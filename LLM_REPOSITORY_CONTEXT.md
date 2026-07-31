# PharmaToxAI: contexto del repositorio para un LLM de planificación

## 1. Finalidad de este documento

Este archivo permite que un LLM externo proponga ampliaciones concretas para
PharmaToxAI sin inventar la arquitectura, duplicar funciones existentes ni
alterar áreas no solicitadas. Describe el estado actual del repositorio, dónde
debe vivir cada tipo de funcionalidad y el estilo que debe exigir el prompt de
implementación resultante.

Este documento no reemplaza la inspección del código. El agente que implemente
un cambio debe abrir los módulos afectados, buscar helpers existentes y
confirmar las firmas vigentes antes de editar.

## 2. Objetivo del proyecto

PharmaToxAI es un paquete científico de Python para flujos QSAR, QSPR, ADMET y
toxicidad química. Cubre la secuencia general:

```text
obtención de datos
  -> curación química
  -> featurización
  -> limpieza de descriptores
  -> partición del dataset
  -> entrenamiento
  -> evaluación y dominio de aplicabilidad
  -> persistencia
  -> inferencia y reportes
```

La prioridad del proyecto es producir código científico explícito, auditable,
determinista y fácil de leer. La claridad y la corrección tienen prioridad
sobre la abstracción, la concisión y los patrones de diseño.

## 3. Tecnología y empaquetado

- Paquete: `pharmatoxai`.
- Versión declarada en `setup.py`: `0.3.0`.
- Código fuente: diseño `src`, bajo `src/pharmatoxai/`.
- Python: `>=3.11`.
- Instalación de desarrollo: `python -m pip install -e .`.
- Dependencias: se declaran en `requirements.txt` y `setup.py` las consume.
- Entornos de referencia: `environment.yml` y `environment-gpu.yml`.
- CI actual: Python 3.11 e instalación editable; el workflow se centra en
  validar imports.

Dependencias centrales ya presentes: NumPy, pandas, SciPy, statsmodels,
scikit-learn, XGBoost, LightGBM, CatBoost, imbalanced-learn, SHAP, PyTorch,
RDKit, MordredCommunity, PaDELPy, PyTDC, ChEMBL webresource client,
matplotlib, seaborn, UMAP, py3Dmol, Streamlit y motores tabulares.

Algunos flujos requieren herramientas externas:

- xTB debe estar disponible como ejecutable en `PATH` para cálculos cuánticos.
- PaDEL requiere Java.
- CPU y GPU tienen archivos de entorno distintos.

No se debe agregar una dependencia nueva salvo que la función solicitada la
necesite realmente y no exista una alternativa dentro del proyecto. Si se
agrega, debe declararse en `requirements.txt` y revisarse su impacto en los
entornos.

## 4. Estructura relevante

```text
PharmaToxAI/
├── src/pharmatoxai/       # implementación reutilizable del paquete
├── notebooks/             # documentos científicos y flujos demostrativos
├── docs/                  # documentación temática y referencia de API
├── scripts/               # CLI, verificaciones, ejemplos y pruebas ejecutables
├── examples/              # ejemplos pequeños y autocontenidos
├── apps/streamlit_app/     # cliente de inferencia separado del núcleo
├── models/                # artefactos de modelos; no son código fuente
├── .github/workflows/      # automatización de CI
├── requirements.txt       # dependencias de Python
├── environment.yml        # entorno CPU
├── environment-gpu.yml    # entorno con soporte GPU
├── setup.py               # metadatos y empaquetado
├── README.md              # visión general y ejemplos de uso
└── CONTRIBUTING.md        # convenciones de contribución
```

No deben enviarse como contexto de código ni modificarse para ampliar la API:
`.git/`, `.conda/`, `.idea/`, outputs de notebooks, datasets CSV, pesos,
paquetes de modelos, archivos Ketcher compilados y otros artefactos generados.

## 5. Responsabilidad de los módulos

### Datos y fuentes externas

- `data_io.py`: carga, validación y guardado de datos tabulares; CSV/TSV,
  Parquet, Excel, Pickle, HDF5, JSON, SQL y URL.
- `database_download.py`: obtención y ensamblado de datos de PubChem, ChEMBL,
  TDC, ZINC, EPA DSSTox y resolución CIR de nombres, CAS y SMILES.

### Curación y química básica

- `curation.py`: validación y estandarización de SMILES, sales, tautómeros,
  estereoquímica, InChIKey, mezclas, deduplicación y outliers.
- `physchem_utils.py`: constantes, unidades, concentraciones, pIC50/IC50,
  peso molecular, dosis, tabla periódica y ecuaciones fisicoquímicas simples.
- `alerts.py`: alertas estructurales y reglas de drug-likeness.
- `nitrosamine.py`: patrones, atributos, puntuación, visualización y análisis de
  nitrosaminas.

### Representación molecular

- `featurization.py`: descriptores RDKit y personalizados, Mordred, PaDEL,
  fingerprints Morgan/MACCS, similitud de Tanimoto, MolFeat y codificación
  categórica relacionada con features.
- `molfeat_featurization.py`: integraciones específicas de MolFeat, incluidas
  representaciones clásicas, farmacóforos y modelos preentrenados.
- `qm_featurization.py`: geometría 3D, ejecución de xTB, parsing de WBO, ESP y
  Fukui, tablas atómicas, resúmenes y exportaciones ricas.

### Preparación del dataset

- `feature_cleaning.py`: coerción numérica, NaN/inf, imputación, varianza,
  correlación, VIF, cardinalidad, shift, señal, PCA, leverage y selección.
- `discretization.py`: discretización binaria, multiclase y por cuantiles.
- `splitting.py`: particiones random, estratificadas, por scaffold,
  scaffold-estratificadas, Kennard-Stone y Butina; controles de solapamiento.
- `augmentation.py`: randomización de SMILES, ruido en descriptores, SMOGN,
  GMM y experimentos de aumento.
- `synthetic.py`: generación de datasets sintéticos para escenarios QSAR.

### Modelado

- `training.py`: regresión y clasificación, validación cruzada, selección,
  refinamiento, ensembles, RFE, soporte GPU y persistencia de experimentos.
- `nn_models.py`: construcción y configuraciones de MLP de PyTorch.
- `nn_training.py`: seeds, tratamiento de NaN, loaders, escalado,
  entrenamiento y predicción de redes neuronales.
- `submodeling.py`: modelos por cluster, modelos de residuales y
  mixture-of-experts.
- `workflows.py`: orquestaciones de alto nivel; no debe absorber lógica de
  dominio que pertenezca a un módulo específico.

### Evaluación, explicación, persistencia e inferencia

- `evaluation.py`: métricas de regresión y clasificación, calibración,
  umbrales, ROC/PR, SHAP, permutation importance, gráficos, incertidumbre y
  dominio de aplicabilidad mediante T2, Mahalanobis robusta y k-NN.
- `model_persistence.py`: guardado y carga de modelos, paquetes portables,
  pipelines, metadatos, listado, eliminación y resúmenes.
- `inference.py`: predicción individual, batch y ensemble; validación de
  features, incertidumbre, inspección del modelo y búsqueda Tanimoto.
- `nn_model_persistence.py`: persistencia y metadatos de modelos neuronales.
- `nn_inference.py`: inferencia desde modelos neuronales guardados.
- `generate_qmrf.py`: metadatos, resúmenes y reportes QMRF en formatos de
  intercambio, Word y texto.

### Inspección y presentación

- `eda.py`: inspección del dataset, variables, correlación, PCA, t-SNE, UMAP,
  clustering, espacio químico, scaffolds, outliers y transformaciones target.
- `visualization.py`: moléculas 2D/3D, colores atómicos, SMARTS, fingerprints,
  descriptores y overlays en matplotlib.
- `apps/streamlit_app/`: cliente local de inferencia. Debe permanecer separado
  del núcleo: consume la API del paquete y no alberga entrenamiento ni una
  segunda implementación de la lógica científica.

### Superficie pública

`src/pharmatoxai/__init__.py` contiene `_EXPORTS`, un mapa de símbolos a
módulos cargados de forma diferida mediante `__getattr__`. Una función nueva no
debe exportarse automáticamente desde la raíz. Se agrega a `_EXPORTS` solo si
forma parte deliberada de la API pública de alto nivel. Antes de hacerlo hay que:

1. confirmar que no exista un símbolo equivalente;
2. preservar nombres legacy que mantengan compatibilidad;
3. importar directamente desde el módulo en ejemplos y documentación cuando
   no sea necesaria una exportación raíz;
4. verificar que `import pharmatoxai` y el acceso diferido funcionen.

## 6. Regla para decidir dónde implementar

El LLM debe elegir el módulo por responsabilidad, no por el archivo mencionado
en un ejemplo. Reglas orientativas:

| Necesidad | Ubicación principal |
|---|---|
| Nueva fuente o consulta de datos | `database_download.py` |
| Nuevo formato de archivo | `data_io.py` |
| Cambiar explícitamente una estructura química | `curation.py` |
| Nuevo descriptor o fingerprint | `featurization.py` |
| Resultado de xTB o propiedad atómica QM | `qm_featurization.py` |
| Filtrado/selección de columnas descriptoras | `feature_cleaning.py` |
| Estrategia de train/test split | `splitting.py` |
| Entrenamiento sklearn/boosting | `training.py` |
| Arquitectura o entrenamiento PyTorch | `nn_models.py` / `nn_training.py` |
| Métrica, AD, SHAP o gráfico evaluativo | `evaluation.py` |
| Serialización y paquete portable | `model_persistence.py` |
| Predicción con un modelo entrenado | `inference.py` |
| Gráfico molecular reutilizable | `visualization.py` |
| Flujo demostrativo | notebook, usando funciones de `src/pharmatoxai` |
| Interfaz local de predicción | `apps/streamlit_app/` |

Si una ampliación cruza responsabilidades, se divide en helpers pequeños en
sus módulos naturales y se conecta con una capa de orquestación mínima. No se
deben fusionar módulos ni crear un wrapper nuevo para evitar entender la API
existente.

## 7. Estilo obligatorio del código

El prompt de implementación debe exigir lo siguiente:

- Preferir funciones planas a clases. Crear una clase solo si se solicita o si
  debe ajustarse a un protocolo externo que realmente la requiera.
- Funciones enfocadas, componibles y de una sola responsabilidad.
- Código lineal, explícito, predecible y legible de arriba hacia abajo.
- Nombres descriptivos; evitar abreviaturas opacas y expresiones densas.
- Variables intermedias cuando aclaren el cálculo.
- Sin metaprogramación, patrones de diseño, herencia o capas abstractas no
  solicitadas.
- Sin estado global oculto ni modificaciones silenciosas de datos.
- Sin `print` ni nuevos frameworks de logging salvo petición expresa.
- Type hints en las firmas nuevas o modificadas.
- `from __future__ import annotations` al comienzo de archivos Python nuevos y,
  cuando se toque un archivo existente que no lo tenga, revisar su adición sin
  romper el orden legal de imports.
- Cada función pública debe tener docstring desde su creación: propósito,
  parámetros y retorno. No incluir detalles internos ni placeholders.
- Helpers internos deben comenzar con `_`.
- Mantener las firmas y resultados existentes salvo autorización explícita.
- No refactorizar código vecino solo por preferencia estética.
- No capturar excepciones de manera amplia para esconder errores.
- Fallar de forma explícita con una excepción útil cuando el input sea inválido.
- Copiar un `DataFrame` antes de mutarlo si el contrato no declara mutación.
- Preservar índices de pandas cuando deban alinearse resultados y muestras.
- Propagar `random_state` y fijar seeds en operaciones estocásticas.
- Evitar defaults mutables en nuevas firmas.

Antes de escribir una función, buscar por nombre, concepto y operación en todo
`src/pharmatoxai`. Si existe un helper adecuado, debe reutilizarse o ampliarse
en lugar de copiarse.

## 8. Reglas científicas y de datos

- No inferir ni modificar química sin que la transformación sea solicitada.
- Preservar cargas, estereoquímica, tautomeros y fragmentos según el contrato de
  la función; cualquier transformación debe ser visible y documentada.
- Usar RDKit y los helpers químicos existentes del proyecto.
- Los descriptores deben ser deterministas.
- No producir leakage entre entrenamiento y validación: imputadores,
  escaladores, PCA, selección y thresholds se ajustan con train y se aplican a
  test.
- Para evaluación final, considerar split por scaffold cuando sea pertinente.
- Mantener nombres y orden de features entre entrenamiento, persistencia e
  inferencia.
- Tratar NaN e infinitos explícitamente de acuerdo con el modelo y el contrato;
  no descartarlos o imputarlos de forma silenciosa.
- El dominio de aplicabilidad debe calibrarse con entrenamiento y conservar la
  alineación de índices al devolver flags para test.
- Los paquetes de modelo deben evitar rutas absolutas y conservar metadatos,
  nombres de features y artefactos necesarios para inferencia reproducible.

## 9. Notebooks

Los notebooks son documentos científicos, no la implementación canónica del
paquete.

- Mantener narrativa lineal y celdas simples con una finalidad clara.
- Importar la lógica reutilizable desde `src/pharmatoxai`.
- No copiar funciones extensas del paquete a una celda.
- Evitar estado oculto y reutilización confusa de variables lejanas.
- Nombrar resultados intermedios de forma explícita.
- Hacer que tablas y gráficos sean interpretables sin leer el código.
- No ejecutar notebooks completos salvo que se solicite o sea imprescindible.
- Para una edición `.ipynb`, validar al menos JSON, sintaxis de celdas Python y
  estructura con `nbformat`; ejecutar solo pruebas pequeñas y pertinentes.
- No guardar outputs o execution counts salvo petición explícita.

Si un notebook revela una función generalizable, la función se implementa en
el módulo correspondiente y el notebook queda como ejemplo/orquestación.

## 10. Documentación, ejemplos y pruebas

La entrega de una función no termina al escribir el código. El alcance mínimo
de validación debe ser proporcional al cambio:

1. comprobar sintaxis del archivo modificado;
2. comprobar el import en el entorno solicitado;
3. ejecutar un smoke test pequeño con datos realistas;
4. ejecutar las pruebas existentes directamente relacionadas;
5. añadir una prueba aislada cuando la funcionalidad nueva lo justifique;
6. actualizar el documento de `docs/` correspondiente y/o un ejemplo solo si
   la API pública cambia;
7. validar exports diferidos si se modifica `__init__.py`.

Comandos orientativos, que deben adaptarse al entorno real:

```bash
python -m py_compile src/pharmatoxai/modulo_afectado.py
python scripts/check_imports.py
python scripts/test_area_relacionada.py
python scripts/verify_notebooks.py
```

No afirmar que una función funciona sin aportar una comprobación concreta. Si
una dependencia opcional o un ejecutable externo impide la prueba completa,
debe indicarse con precisión qué sí se validó y qué quedó pendiente.

## 11. Compatibilidad y alcance

- Los cambios deben ser mínimos y backward compatible por defecto.
- No renombrar funciones, parámetros, columnas o claves retornadas sin permiso.
- No eliminar aliases legacy.
- No cambiar defaults existentes para “mejorarlos” incidentalmente.
- No editar notebooks, documentación, frontend o exports si la función pedida
  no lo requiere.
- No tocar modelos ni datasets versionados para probar una función.
- Preservar cambios locales del usuario y no reformatear archivos completos.
- No corregir defectos ajenos al pedido dentro del mismo cambio; reportarlos por
  separado si bloquean la validación.

## 12. Estado observado que debe verificarse antes de ampliar

En la inspección usada para crear este documento se detectaron errores de
sintaxis preexistentes en:

- `src/pharmatoxai/feature_cleaning.py`, alrededor de la línea 372, por dos
  imports concatenados en una misma línea.
- `src/pharmatoxai/synthetic.py`, alrededor de la línea 6.

No se corrigieron porque este trabajo solo documenta el repositorio. El agente
implementador debe volver a comprobarlos. Si afectan la ampliación solicitada,
debe informar el bloqueo y proponer una corrección acotada; no debe atribuirlos
al cambio nuevo ni arreglarlos silenciosamente.

También existen algunas clases históricas (`PharmaToxCurator`, `DataCleaner` y
adaptadores tipo estimator en evaluación). Su presencia no autoriza a diseñar
nuevas APIs orientadas a objetos: la convención vigente sigue siendo preferir
funciones.

## 13. Información que debe pedir el LLM para una ampliación

Antes de redactar el prompt final, el LLM debe obtener o inferir con seguridad:

1. función científica o técnica deseada;
2. inputs, tipos, nombres de columnas y unidades;
3. outputs exactos y formato esperado;
4. comportamiento ante SMILES inválidos, NaN, infinitos y filas fallidas;
5. si se procesa una molécula, una lista o un `DataFrame`;
6. necesidad de CPU, GPU, red, Java o xTB;
7. determinismo y `random_state`;
8. compatibilidad que debe preservarse;
9. módulo o API existente con la que debe integrarse;
10. pruebas o ejemplos de aceptación;
11. necesidad real de exportar desde `pharmatoxai.__init__`;
12. archivos explícitamente dentro y fuera de alcance.

Si falta una decisión que cambiaría materialmente el comportamiento científico,
no debe inventarla. Debe formular una pregunta concreta.

## 14. Formato obligatorio del prompt que producirá el otro LLM

El resultado debe ser un prompt de implementación, no código especulativo. Debe
usar esta estructura:

```text
OBJETIVO
Una descripción concreta y verificable del resultado.

CONTEXTO EXISTENTE
Módulos, funciones y contratos que deben inspeccionarse/reutilizarse.

ARCHIVOS DENTRO DEL ALCANCE
Lista cerrada o criterios precisos para determinarla.

ARCHIVOS FUERA DEL ALCANCE
Áreas que no deben tocarse.

CAMBIOS REQUERIDOS
Comportamiento detallado, inputs, outputs, errores, unidades y casos límite.

INTEGRACIÓN
Cómo se conecta con la API existente y si requiere export, documentación o
notebook.

ESTILO OBLIGATORIO
Funciones simples, type hints, docstrings, sin abstracciones o dependencias no
solicitadas, y preservación de compatibilidad.

CRITERIOS DE ACEPTACIÓN
Casos observables que determinan que el trabajo está completo.

VALIDACIÓN
Imports, pruebas específicas y smoke tests que deben ejecutarse.

ENTREGA
Resumen de archivos cambiados, decisiones, pruebas realizadas y limitaciones.
```

El prompt debe ordenar primero inspeccionar el estado actual y presentar un
plan breve; después implementar y validar. No debe dar por ciertas firmas que
no haya comprobado en el código.

## 15. Plantilla para solicitar el prompt

Se puede enviar al LLM externo este documento junto con la siguiente petición:

```text
Lee completamente LLM_REPOSITORY_CONTEXT.md. Quiero ampliar PharmaToxAI con la
siguiente capacidad:

[DESCRIBIR AQUÍ LA CAPACIDAD]

Analiza la arquitectura descrita y hazme únicamente las preguntas que cambien
materialmente el diseño científico o el contrato de la API. Después produce un
prompt de implementación autosuficiente usando exactamente la estructura de la
sección 14.

El prompt debe indicar al agente implementador qué archivos y funciones debe
inspeccionar antes de editar, dónde debe residir la lógica reutilizable, qué
helpers debe buscar, qué archivos quedan fuera del alcance y cómo demostrar que
la implementación funciona. Debe exigir cambios mínimos, legibles y compatibles
con el estilo de PharmaToxAI. No inventes APIs ni propongas una reestructuración
general del repositorio.
```

## 16. Checklist final para evaluar el prompt producido

- ¿Nombra el resultado, no solo una idea general?
- ¿Identifica el módulo correcto por responsabilidad?
- ¿Ordena buscar y reutilizar funciones existentes?
- ¿Define inputs, outputs, errores, unidades y casos límite?
- ¿Distingue lógica reutilizable, notebook y frontend?
- ¿Preserva química, índices, features, seeds y ausencia de leakage?
- ¿Limita archivos y evita refactors incidentales?
- ¿Exige docstrings, type hints y funciones simples?
- ¿Aclara si cambia la API pública o `__init__.py`?
- ¿Incluye pruebas pequeñas y verificables?
- ¿Evita dependencias nuevas innecesarias?
- ¿Pide informar limitaciones reales de validación?

Si alguna respuesta es negativa, el prompt todavía no está listo para alimentar
al agente implementador.
