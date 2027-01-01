# Guía para agentes de PharmaToxAI

## Propósito y criterio de trabajo

PharmaToxAI es una **biblioteca Python modular de investigación** para QSAR,
QSPR, ADMET y toxicidad química. Permite construir flujos propios desde notebooks,
scripts e IDEs: datos → curación → representaciones moleculares → preparación y
split → entrenamiento/CV → evaluación y dominio de aplicabilidad → persistencia,
inferencia e informes. No convertirla en una aplicación monolítica ni imponer un
nuevo framework de pipelines.

La prioridad es **preservar el comportamiento científico, la compatibilidad y la
legibilidad**. El código explícito que el autor puede leer y mantener tiene valor,
aunque admita una implementación más rápida o breve. No optimizar por iniciativa
propia: primero demostrar un problema relevante, medirlo y verificar equivalencia.

- Comunicarse en español, de forma clara, profesional y concisa. Conservar el
  idioma y los términos técnicos del archivo que se está editando.
- Implementar lo solicitado y verificarlo; no limitarse a una propuesta.
- Trabajar con autonomía en exploración, correcciones pequeñas y comprobaciones,
  manteniendo informado al usuario de decisiones importantes.
- Consultar antes de cambios importantes de arquitectura, contratos, configuración
  crítica, eliminación de archivos o acciones destructivas.
- No crear commits, hacer push, publicar ni cerrar issues automáticamente sin
  autorización explícita. La trazabilidad no implica permiso para publicar.

## Antes de editar

1. Ejecutar `git status --short`. Identificar cambios previos, incluso archivos sin
   seguimiento; no descartarlos, sobrescribirlos ni incluirlos en otra tarea.
2. Leer las secciones relevantes de `README.md` y `CONTRIBUTING.md`; luego el doc
   del módulo, la función afectada, sus consumidores y los tests relacionados.
   Buscar con `rg` y leer porciones concretas, sin cargar todo el repositorio.
3. Revisar GitHub desde este checkout:
   ```bash
   gh issue list --state open --limit 100
   gh api 'repos/{owner}/{repo}/milestones?state=open'
   gh issue view NUMERO
   ```
   Si hay más resultados, paginar. Leer criterios, comentarios y dependencias del
   issue pertinente. Si GitHub no está disponible, informar esa limitación y
   continuar con la evidencia local; no inventar estados ni bloqueos.
4. Si el usuario pregunta qué sigue, partir de issues y milestones abiertos.
   Para una implementación, identificar el issue relacionado y explicitar alcance
   y aceptación antes de editar. Si no existe, proponer uno proporcionado; no
   crear issues/milestones ajenos ni convertir una consulta o ajuste documental
   aislado en un trámite obligatorio.
5. Contrastar docs y ejemplos con firmas, retornos y tests reales. Un ejemplo
   antiguo, comentario, idea o issue abierto no prueba que una función exista o
   funcione. Ante discrepancias, señalarlas y resolver solo las de la tarea.

## Mapa del repositorio y dónde intervenir

| Área | Responsabilidad y precaución |
| --- | --- |
| `src/pharmatoxai/` | Código de la biblioteca; layout `src`. Extender el módulo responsable antes de crear wrappers o capas nuevas. |
| `__init__.py` | API pública mediante `_EXPORTS` e imports diferidos. Mantener alias y evitar cargar dependencias opcionales al importar el paquete. |
| `data_io.py`, `database_download.py` | Archivos tabulares y fuentes externas. Separar acceso remoto de pruebas locales. |
| `curation.py`, `alerts.py`, `nitrosamine.py`, `physchem_utils.py` | Identidad química, estandarización, alertas y unidades. No cambiar criterios químicos silenciosamente. |
| `featurization.py`, `qm_featurization.py`, `molfeat_featurization.py`, `transformer_featurization.py`, `graph_featurization.py` | Descriptores, fingerprints, xTB, embeddings y grafos; respetar esquemas y dependencias de cada backend. |
| `feature_cleaning.py`, `splitting.py`, `discretization.py`, `augmentation.py` | Preparación y particiones. La limpieza numérica no debe incorporar decisiones químicas o modelado. |
| `training.py`, `nn_models.py`, `nn_training.py` | Modelos clásicos, dispatch y redes PyTorch. Preservar pipelines y contratos de artefactos. |
| `gnn_models.py`, `pyg_models.py`, `pyg_training.py` | Backends de grafos con capacidades distintas. No intercambiar DeepChem y PyG por conveniencia. |
| `evaluation.py`, `uncertainty.py`, `read_across.py`, `activity_cliffs.py` | Métricas, AD, intervalos y análisis de análogos. No confundir sus interpretaciones. |
| `model_persistence.py`, `nn_model_persistence.py`, `model_bundle.py`, `inference.py`, `nn_inference.py` | Guardado/carga e inferencia coherentes con el entrenamiento. Reutilizar la persistencia existente. |
| `workflows.py`, `submodeling.py`, `scaffold_qsar.py` | Composición de operaciones existentes; evitar duplicar la lógica de módulos base. |
| `generate_qmrf.py`, `reporting_evidence.py`, `docs/regulatory/` | Informes y evidencia trazable. Un informe generado no certifica cumplimiento regulatorio. |
| `notebooks/` | Ejemplos y flujos de investigación; también consumidores de la API. |
| `scripts/` | CLIs, ejemplos, diagnósticos y comprobaciones manuales; no todos los `test_*.py` son tests de la suite. |
| `tests/` | Suite pytest de regresión e invariantes. |
| `docs/`, `README.md` | Alcance, API y guías del usuario. Actualizar solo lo afectado por el cambio. |
| `demo/`, `index.md`, `_config.yml`, `.github/workflows/` | Demo ONNX, sitio Jekyll y CI/releases. Mantener separados de la biblioteca. |
| `third_party/` | Material de terceros: conservar licencias y atribuciones; no editar como código propio. |

## Estilo y compatibilidad

- Seguir `CONTRIBUTING.md`: funciones enfocadas, imports explícitos en ejemplos,
  type hints en firmas nuevas y docstrings informativos sin redundancia.
- Respetar el estilo local aunque no sea uniforme entre módulos. No reformatear
  archivos completos, renombrar masivamente ni modernizar tipos incidentalmente.
- Preferir funciones y pasos explícitos con variables descriptivas. Evitar clases,
  registries, factories, decoradores y abstracciones añadidas sin necesidad real.
  Conservar las clases existentes cuando forman parte del contrato (estimadores,
  `DataCleaner`, wrappers de redes); no reemplazarlas por una preferencia estética.
- No dividir módulos grandes ni crear wrappers de módulos consolidados como parte
  de un arreglo puntual. Reutilizar lógica existente sin una refactorización amplia.
- Preservar nombres públicos, alias legacy, argumentos posicionales, defaults,
  tipos de retorno, claves de diccionarios, nombres de columnas y formatos de disco.
  Antes de cambiar una firma, buscar usos en `src/`, `tests/`, `scripts/` y notebooks.
- Mantener compatibilidad sklearn (`fit`, `predict`, `get_params`, clonación) donde
  corresponda, y las rutas de dispatch y exportación públicas existentes.
- No ocultar fallos con `except Exception: pass`, supresión global de warnings,
  predicciones ficticias o eliminación silenciosa de filas/features. Corregir la
  causa y emitir errores útiles conforme al contrato del módulo.
- No agregar dependencias, cambiar presets, semillas, número de hilos, CPU/GPU o
  precisión numérica sin una necesidad concreta de la tarea.

## Invariantes científicos que no se deben romper

1. **Identidad y alineación.** Mantener correspondencia entre moléculas, índices,
   SMILES, features, targets, grupos, grafos y predicciones. Aplicar máscaras de
   manera conjunta; no hacer `reset_index` o convertir a arrays sin comprobar
   correspondencia y orden. Registrar descartes y sus motivos.
2. **Curación explícita.** No modificar estereoquímica, sales, tautómeros,
   duplicados, endpoints o unidades por conveniencia. Respetar opciones existentes
   y conservar trazabilidad hacia el dato original.
3. **Fit solo con training.** Imputación, filtros aprendidos, escalado, PCA, RFE,
   transformación del target y otras selecciones deben ajustarse con training y
   aplicarse a validación/test. En CV, reajustarlos dentro de cada fold; durante
   tuning, también dentro de los folds internos. No limpiar todo el dataset antes
   de CV para obtener métricas supuestamente independientes.
4. **Grupos y scaffolds.** Respetar particiones químicas acordadas y grupos tanto
   en CV externa como interna. No sustituir grouped CV por random CV como fallback
   silencioso. Comprobar intersecciones vacías y alineación de grupos.
5. **Hold-out reservado.** Seleccionar modelos, features, hiperparámetros y umbrales
   con training/CV/OOF; evaluar test al final. Respetar `dev_cv` y `final_eval` donde
   estén implementados y sus manifiestos. No afirmar que todos los workflows ya
   aíslan el hold-out: verificar cada camino y los issues pendientes.
6. **Evaluación honesta.** Distinguir train, validación, tuning, OOF y test. Conservar
   la escala del target y el orden de clases/probabilidades. No interpretar AD como
   incertidumbre calibrada ni atribuciones latentes como explicación causal química.
7. **Persistencia reproducible.** Conservar features y su orden, preprocesadores,
   transformaciones, clases, metadata, versiones y artefactos de AD. Evitar escalar
   dos veces o recalcular transformaciones al inferir. Verificar round-trip de
   guardado/carga cuando se modifique esta ruta.
8. **Backends opcionales.** Comprobar capacidades reales por tarea/modelo y mantener
   errores claros ante combinaciones no soportadas. PyG es experimental; consultar
   `docs/pyg_integration.md`. Reutilizar grafos precalculados compatibles sin mutarlos
   ni regenerarlos; validar su esquema e identidad molecular.

Si un comportamiento existente viola estos invariantes, no perpetuar el error ni
corregirlo mediante un cambio de alcance oculto: describir el problema y preparar
una corrección acotada, con evidencia y prueba de regresión.

## Ejemplos, notebooks e ideas

- Seguir la secuencia existente: `01` EDA, `02` featurización/limpieza/split,
  `03` entrenamiento clásico o deep learning, `04` inferencia/AD, `05–06`
  visualización, `07` submodelado y `08` encoding; hay además notebooks especializados.
- Preservar ejemplos previos, títulos, orden didáctico y configuraciones útiles.
  Ampliar el ejemplo relacionado antes de crear un tutorial paralelo redundante.
- Explicar en el notebook para qué sirve cada modelo o paso, sus variables,
  entradas, salidas y cómo interpretar resultados y gráficos. Para principiantes,
  construir la explicación desde cero, sin convertirla en ejercicios no pedidos.
- Si el usuario pide solo código en celdas, editar y validar estáticamente; dejar
  instalación y ejecución a su cargo. No ejecutar notebooks completos por defecto:
  pueden entrenar, descargar datos, requerir GPU o sobrescribir artefactos.
- Editar solo las celdas necesarias. No limpiar outputs, cambiar metadata/kernel ni
  reserializar todos los notebooks por iniciativa propia.
- Los ejemplos pueden estar desactualizados. Verificar firmas y retornos antes de
  copiarlos; mantener el estilo secuencial sin reproducir errores científicos.
- Distinguir ideas/prototipos, funciones implementadas y funciones verificadas.
  Una propuesta de GUI o un backend mencionado no autoriza otra arquitectura.

## Entorno y verificación

- Revisar `pyproject.toml`, `setup.py`, `requirements.txt` y los extras antes de
  instalar. `pyproject.toml` declara Python `>=3.11,<3.13`; preferir 3.11 como CI.
- Identificar el intérprete activo y la procedencia de `pharmatoxai` para no probar
  otra instalación. Mantener el gestor elegido (uv, Conda o venv/pip); no mezclar
  gestores ni instalar el extra `all` por defecto. No modificar el entorno global.
- Los extras incluyen `test`, `notebooks`, `pyg`, `deepchem`, `onnx`, `molfeat`, etc.
  PaDEL requiere Java y los flujos xTB un ejecutable compatible en PATH. CUDA y
  servicios remotos requieren comprobación propia, no solo un import exitoso.
- Comandos desde la raíz, con el Python del entorno correcto:
  ```bash
  python -m compileall -q src
  PYTHONPATH=src python -m pytest -q tests/test_ARCHIVO_RELACIONADO.py
  python scripts/run_tests.py
  ```
  Sustituir el nombre de test por archivos existentes. El runner ejecuta `tests/`
  y escribe JUnit en `test-results/`; `-- -k EXPRESION` permite filtrar. Para preparar
  un entorno de desarrollo cuando corresponda: `python -m pip install -e '.[test]'`.
- Tras modificar código, ejecutar sintaxis, tests relevantes y luego la suite
  completa cuando el entorno lo permita. Los cambios transversales de training,
  splitting, API o persistencia requieren revisar consumidores y regresiones.
  Usar linter/type checker si están configurados; no introducir uno ni afirmar
  haberlo ejecutado si no existe. Para documentación sola, verificar contenido,
  rutas, comandos y diff; no instalar el stack científico sin necesidad.
- Tests preferentemente pequeños, sintéticos, deterministas, sin red ni descargas.
  Añadir una regresión que ejercite la ruta pública afectada y falle con el bug;
  no un test que solo repita la implementación. No rebajar asserts para que pase.
- Para CV revisar `test_grouped_training.py`, `test_training_cv_integrity.py`,
  `test_training_external_cv.py`, `test_cv_preprocessing_leakage.py` y tests de
  limpieza/splitting según alcance. Para persistencia e inferencia, revisar bundle,
  ONNX y artefactos NN cuando corresponda.
- `scripts/verify_notebooks.py` es una ayuda estática basada en AST/regex: revisar
  sus hallazgos; no equivale a ejecutar los notebooks ni valida todos sus contratos.
- `.github/workflows/validate.yml` comprueba sintaxis y subconjuntos de tests;
  `uv-install.yml` comprueba instalación/imports en Linux. CI verde no demuestra
  que toda la suite, los extras, GPU o todos los sistemas operativos funcionen.
- Informar comandos ejecutados, resultados, skips y limitaciones. Un fallo por
  dependencias faltantes es un bloqueo de validación, no una prueba superada.
  No declarar validado código con checks fallidos ni reparar problemas ajenos
  silenciosamente para conseguir una suite verde.

## GitHub, datos y cierre de tarea

- Consultar siempre el estado actual de issues: no usar una lista congelada como
  backlog. Al revisar esta guía (2027-01-01) estaban abiertos #116 (entorno pytest),
  #117 (tests CLI/nested CV) y #118 (hold-out en `quick_qsar_workflow`), en los
  milestones `Testing & CI Verification` y `Strict CV & Hold-out Isolation`.
  Son pendientes de seguimiento, no requisitos ya certificados ni tareas añadidas
  automáticamente a cada intervención.
- Mantener trazabilidad del issue pertinente en el informe y, si se autoriza un
  commit/PR, usar Conventional Commits con referencia `(#NUMERO)`. No cerrar un
  issue con aceptación incompleta. No editar versiones, tags o changelog manualmente
  para una tarea ordinaria: el proyecto usa Release Please.
- No borrar artefactos o archivos por parecer obsoletos: verificar imports, usos
  dinámicos, notebooks y entradas independientes, y pedir autorización para borrado.
- Respetar `DATA_PROVENANCE.md`, `LICENSE`, `NOTICE` y atribuciones de terceros.
  No restaurar/publicar datos o modelos retirados sin verificar derechos y origen.
  No cargar pickle/joblib no confiables ni exponer tokens o datos sensibles.
- Al terminar, revisar el diff y `git status --short`; entregar resumen breve,
  archivos modificados, verificaciones realmente ejecutadas y pendientes concretos.
  Evitar pegar archivos o bloques de código completos en el chat.
