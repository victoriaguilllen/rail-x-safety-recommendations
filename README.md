# RAIL-X: del accidente a la recomendación de seguridad

Proyecto final de **Explainable Artificial Intelligence** (Universidad Pontificia Comillas, 2026/2027).

**Web:** https://victoriaguilllen.github.io/rail-x-safety-recommendations/
**Informe:** [`report/informe_es.pdf`](report/informe_es.pdf) (español) y [`report/report_en.pdf`](report/report_en.pdf) (inglés)

## De qué va

Tras cada accidente ferroviario, la CIAF publica un informe con hechos, análisis, causas y recomendaciones de seguridad. RAIL-X entrena un modelo que lee los hechos, el análisis y las causas (nunca las recomendaciones) y predice qué tipo de recomendación se emitió: infraestructura, señalización, material rodante, formación, procedimientos, gestión de la seguridad o pasos a nivel.

El objetivo no es recomendar, sino **auditar el archivo con explicabilidad**: ver en qué pasajes se apoya cada recomendación, qué temas se analizaron y no se recomendaron (y si el informe explica por qué), y qué lecciones se repiten. El interlocutor es la AITAT, que hereda el archivo de la CIAF.

- **Datos:** 299 informes de la CIAF (2006-2026) de la Agencia Ferroviaria de la UE; etiquetas validadas con anotación manual (kappa 0,92).
- **Modelo principal:** embeddings `multilingual-e5-base` de fragmentos de 200 palabras + regresión logística, con nombres propios anonimizados. F1 0,67 y AUC 0,82 en test (2016+), frente a 0,39 y 0,76 del baseline TF-IDF.
- **XAI:** contribución exacta por fragmento y por sección, IG, SHAP y LIME por palabra, contrafactuales, informes parecidos, IG global y sanity checks. Caso de estudio: Angrois (2013).
- **Uso de las explicaciones:** detectaron dos fugas de la etiqueta y que el modelo memorizaba nombres de casos (corregido con antes/después), y sirven para auditar los 299 informes.
- **Extensión tabular:** 30.717 accidentes de la FRA (EE. UU.) con LightGBM, TreeSHAP y DiCE.

> La XAI explica **el modelo** y, a través de él, el criterio con que se recomendó; no explica las causas de los accidentes ni atribuye responsabilidades.

## Web

Lista los 299 informes con un resumen de la auditoría en dos frases y sus alertas. Para cada informe muestra qué respalda el texto, el mapa de fragmentos, la cascada de la puntuación, contrafactuales, palabras (IG, SHAP, LIME), el motivo para no recomendar, sucesos en el mismo lugar e informes parecidos. Cada informe lo analiza un modelo que no lo vio. También analiza un informe nuevo en el navegador, sin enviarlo a ningún servidor.

Para verla en local: `python -m http.server -d site` y abrir http://localhost:8000.

## Reproducibilidad

### 1. Instalación

Python 3.11 (en macOS, LightGBM necesita OpenMP: `brew install libomp`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # versiones exactas probadas (las directas están en requirements.in)
```

### 2. Qué está en el repositorio y qué se descarga

| Versionado | No versionado (se regenera) |
|---|---|
| Código (`src/`), notebooks, tests | PDFs y texto de los informes (`data/`) |
| Etiquetas: LLM y anotación manual (`annotations/`) | Embeddings y modelos entrenados (`models/`, `data/interim/*.npz`) |
| Resultados en CSV y figuras (`reports/`) | |
| Datos de la web (`site/data/`) e informe (`report/`) | |

Las etiquetas están versionadas, así que **no hace falta una clave de API** para reproducir: solo para volver a etiquetar con el LLM.

### 3. Reproducir todo

```bash
bash reproducir.sh            # 3-4 h: descargas, dataset, modelos, XAI, web, figuras, notebooks y tests
bash reproducir.sh --rapido   # omite los pasos más lentos (convergencia de SHAP, IG global, BETO...)
```

El script descarga los informes de la ERA y los datos de la FRA, construye el dataset, comprueba con tests que la entrada no contiene las recomendaciones, entrena los modelos, calcula todas las explicaciones, regenera la web y las figuras del informe y ejecuta los notebooks.

### 4. Reproducir solo los resultados principales

Tras las descargas (`python -m src.data.download_ciaf`, `match_erail`, `extract_text` y `segment`, ~30 min):

| Resultado del informe | Comando |
|---|---|
| Dataset (texto sin recomendaciones + etiquetas) | `python -m src.text.build_dataset` |
| Baseline TF-IDF | `python -m src.text.train_baseline` |
| Modelo principal (anonimizado) y antes/después | `python -m src.text.train_anonymized` (~10 min) |
| IG global y palabras de caso | `python -m src.xai.text_global_ig --anonimizado` (~15 min) |
| Sanity checks | `python -m src.xai.text_sanity --anonimizado` (~15 min) |
| Solo hechos frente a informe completo | `python -m src.text.early_warning --web` (~20 min) |
| Análisis de los 299 informes y capa de auditoría | `python -m src.web.export_reports` (~1 h la primera vez) |
| Figuras del informe | `python -m src.report.figures` |
| BETO y LLM | `python -m src.text.finetune`, `python -m src.text.llm_compare` |
| FRA (tabular) | `python -m src.tabular.train_fra`, `python -m src.xai.fra_shap` |

Semilla fija (`src/utils/seed.py`). El split es temporal: entrenamiento 2006-2012, validación 2013-2015 y test 2016+; Angrois se excluye del entrenamiento.

### 5. Tests

```bash
python -m pytest -q     # 32 tests; los de fuga de las recomendaciones y exclusión de Angrois requieren los datos derivados
```

## Estructura

```
src/          data/ (descarga y segmentación), labeling/, text/ (modelos), tabular/ (FRA), xai/, web/, report/
notebooks/    01 EDA · 02 modelos de texto · 03 XAI de texto · 04 FRA · 05 caso Angrois · 06 consistencia texto-tabla
report/       informe en LaTeX (es/en) y sus figuras
reports/      resultados (CSV) y figuras de los scripts
site/         web estática (GitHub Pages, .github/workflows/pages.yml)
annotations/  etiquetas versionadas
docs/         guía de etiquetado y notas técnicas de resultados
tests/        tests de fuga, anonimización, auditoría y títulos
```

## Datos y software usados

- **Datos:** informes de la CIAF y base ERAIL de la Agencia Ferroviaria de la UE (https://www.era.europa.eu); FRA Form 54 (https://data.transportation.gov, dominio público); nota de la AITAT sobre Urda (29/10/2026), solo como ejemplo y sin incluir el PDF.
- **Modelos:** `intfloat/multilingual-e5-base`, BETO (`dccuchile/bert-base-spanish-wwm-cased`) y Claude (Anthropic) para el etiquetado asistido y como LLM de comparación.
- **Librerías:** pandas, NumPy, scikit-learn, LightGBM, iterative-stratification, PyTorch, Transformers, sentence-transformers, Captum, SHAP, LIME, DiCE, PyMuPDF, matplotlib; en la web, Transformers.js y PDF.js.
