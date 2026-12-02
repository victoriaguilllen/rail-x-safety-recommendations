# RAIL-X: del accidente a la recomendación de seguridad

Proyecto final de **Explainable Artificial Intelligence** (Universidad Pontificia Comillas, 2026/2027).

Sistema explicable que analiza informes de investigación de accidentes ferroviarios (CIAF, España) y predice qué categorías de recomendación de seguridad se derivan de sus hallazgos. Extensión tabular con los microdatos de accidentes de la FRA (EE. UU.). La especificación completa está en [`rail-x-proyecto.md`](rail-x-proyecto.md).

**Herramienta web de auditoría:** https://victoriaguilllen.github.io/rail-x-safety-recommendations/ (carpeta [`site/`](site/)). Lista los 299 informes con un resumen de la auditoría en dos frases y sus alertas (posibles huecos, huecos justificados por el propio informe, recomendaciones con poco respaldo, informes sin recomendaciones, posibles errores de etiqueta, sucesos en el mismo lugar). Para cada informe: resumen de auditoría (con la probabilidad de un modelo que solo lee los hechos), qué respalda el texto, mapa de contribuciones por fragmento, cascada de la puntuación, contrafactuales, palabras (IG, SHAP, LIME), recomendaciones emitidas con el pasaje que trata su tema e informes parecidos. Cada informe lo analiza un modelo que no lo vio (validación cruzada para 2006-2015). También analiza un informe propio en el navegador.

> La XAI de este proyecto explica **el modelo**, no los accidentes. El sistema es una herramienta de apoyo al análisis y no hace afirmaciones sobre investigaciones abiertas.

## Instalación

Requiere Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En macOS, LightGBM necesita OpenMP: `brew install libomp`.

`requirements.in` lista las dependencias directas y `requirements.txt` las versiones exactas probadas.

## Datos

Los datos **no se versionan**. Se regeneran con:

```bash
python -m src.data.download_ciaf      # base ERAIL (Excel) + PDFs de la CIAF desde la ERA (~30 min, con pausas)
python -m src.data.match_erail        # índice PDF <-> investigación ERAIL
python -m src.data.extract_text       # texto limpio de cada PDF
python -m src.data.segment            # secciones: hechos, análisis, causas, recomendaciones
python -m src.data.inventory_pdfs     # calidad de los PDFs
python -m src.data.download_fra       # FRA Form 54 (~250 MB)
```

Etiquetado (fase 2):

```bash
python -m src.labeling.make_sample    # muestra estratificada para anotación manual
python -m src.labeling.llm_label --input data/processed/to_annotate.csv   # requiere ANTHROPIC_API_KEY
python -m src.labeling.llm_label --all
python -m src.labeling.agreement      # kappa y labels.csv
```

Módulo B, texto (fases 3-4):

```bash
python -m src.text.build_dataset      # texto (sin recomendaciones) + etiquetas
python -m src.text.train_baseline     # TF-IDF + regresión logística
python -m src.text.train_embeddings   # embeddings e5 de fragmentos + regresión logística (y modelo principal con recencia)
python -m src.xai.text_global         # términos con más peso y atajos
python -m src.xai.text_global_ig      # IG agregado sobre muchos fragmentos (modelo de embeddings, ~15 min)
python -m src.text.mask_shortcuts     # enmascarar atajos y reentrenar (antes/después)
python -m src.xai.text_sanity         # fidelidad, randomización, estabilidad, IG vs SHAP (~15 min)
python -m src.xai.text_sanity --shap-convergence   # acuerdo IG-SHAP según el presupuesto de SHAP (~40 min)
python -m src.text.mask_shortcuts --embeddings     # enmascarado también en el modelo de embeddings
python -m src.text.train_anonymized   # anonimizar nombres propios: el modelo deja de memorizar casos (~10 min)
python -m src.xai.text_global_ig --anonimizado     # IG global del modelo anonimizado (~15 min)
python -m src.xai.text_sanity --anonimizado        # sanity checks del modelo anonimizado (~15 min)
python -m src.report.figures          # figuras de ejemplos de explicabilidad para el informe (report/figures)
python -m src.xai.text_insights       # evolución, recomendaciones recurrentes, huecos
python -m src.text.compare_models     # IC95 bootstrap del test temporal
python -m src.text.temporal_shift     # correcciones del cambio de distribución temporal
python -m src.text.improve            # 7 variantes del modelo de texto con regla de selección previa
python -m src.text.zero_shot          # zero-shot con las definiciones de la guía de etiquetado
python -m src.text.finetune           # fine-tuning de BETO (~25 min con MPS)
python -m src.text.llm_compare        # modelo principal frente a BETO y a un LLM que lee el informe
python -m src.text.llm_checks         # ¿la ventaja del LLM es criterio compartido con el etiquetador o memoria?
python -m src.text.early_warning --web # solo hechos frente al informe completo (~20 min la primera vez); --nota <pdf> aplica ambos a una nota
```

Puente texto-tabla en FRA (fase 7, requiere el módulo A):

```bash
python -m src.xai.consistency         # acuerdo entre explicaciones TreeSHAP (tabla) y LR (narrativa)
python -m src.tabular.improve_fra     # variables nuevas para FRA (no mejoran)
```

Documentación técnica: [`docs/datos.md`](docs/datos.md) (fuentes y hallazgos), [`docs/fra_variables.md`](docs/fra_variables.md) (fuga en FRA), [`docs/guia_etiquetado.md`](docs/guia_etiquetado.md), [`docs/fra_resultados.md`](docs/fra_resultados.md), [`docs/texto_resultados.md`](docs/texto_resultados.md), [`docs/consistencia_resultados.md`](docs/consistencia_resultados.md).

Web (fase 8): `python -m src.web.export_site` exporta el modelo para el navegador y los ejemplos con SHAP y LIME; `python -m src.web.export_reports` (~1 h la primera vez, por el IG) exporta el análisis de cada informe a `site/data/informes/` y la capa de auditoría (`src/web/audit_reasons.py`: motivos para no recomendar, leídos con reglas de la sección de recomendaciones, que el modelo nunca ve). Para verla en local: `python -m http.server -d site` y abrir http://localhost:8000. Se publica sola en GitHub Pages con [`.github/workflows/pages.yml`](.github/workflows/pages.yml). El navegador reproduce el modelo principal con Transformers.js (`Xenova/multilingual-e5-base` en fp16, mismas probabilidades que Python) y anonimiza igual que Python (paridad 299/299).

Informe: `report/informe_es.tex` y `report/report_en.tex` (figuras con `python -m src.report.figures`).

Todo de una vez: `bash reproducir.sh` (3-4 h; `--rapido` omite los pasos más lentos).

Tests: `python -m pytest -q` (32 tests en unos segundos; los que comprueban la fuga de las recomendaciones y la exclusión de Angrois solo se ejecutan si existen los datos derivados).

## Estructura

```
data/        raw/ (descargas), interim/ (texto extraído), processed/ (dataset y etiquetas)
docs/        guía de etiquetado y notas técnicas de resultados
annotations/ etiquetas versionadas (LLM y anotación manual)
src/         data/, labeling/, text/, tabular/, xai/, web/, utils/
site/        web estática de explicabilidad (GitHub Pages)
notebooks/   análisis comentados
reports/     figures/
models/      modelos entrenados (no versionado)
```

## Estado

- [x] Fase 0. Preparación del repositorio
- [x] Fase 1. Viabilidad del corpus CIAF: 376 PDFs, 299 informes con texto y recomendaciones ([`docs/datos.md`](docs/datos.md))
- [x] Fase 2. Etiquetado: LLM + anotación manual de 169 recomendaciones (69 informes); kappa 0,92 en la categoría principal ([`annotations/manual_annotation.csv`](annotations/manual_annotation.csv), `reports/kappa.csv`)
- [x] Fase 3. Módulo B, modelos: TF-IDF (F1 test 0,39), embeddings e5 entrenados con 2006-2012 (0,56) y **modelo principal**: e5 entrenado con 2006-2015, pesos de recencia y nombres propios anonimizados (**F1 test 0,67, AUC 0,82**; sin anonimizar, 0,66). BETO 0,64; un LLM que lee el informe, 0,83 ([`notebooks/02_modelo_texto.ipynb`](notebooks/02_modelo_texto.ipynb), [`docs/texto_resultados.md`](docs/texto_resultados.md))
- [x] Fase 4. Módulo B, XAI: global, local, sanity checks, enmascarado de atajos, huecos ([`notebooks/03_xai_texto.ipynb`](notebooks/03_xai_texto.ipynb))
- [x] Fase 5. Caso Angrois ([`notebooks/05_angrois.ipynb`](notebooks/05_angrois.ipynb))
- [x] Fase 6. Módulo A, FRA ([`notebooks/04_fra_tabular.ipynb`](notebooks/04_fra_tabular.ipynb), [`docs/fra_resultados.md`](docs/fra_resultados.md))
- [x] Fase 7. Puente: consistencia entre modalidades ([`notebooks/06_consistencia.ipynb`](notebooks/06_consistencia.ipynb), [`docs/consistencia_resultados.md`](docs/consistencia_resultados.md))
- [x] Fase 8. Cierre: reproducibilidad (`reproducir.sh`, tests), web interactiva ([`site/`](site/))

## Referencias

### Datos
- Informes finales de la CIAF, alojados por la European Union Agency for Railways (ERA): https://www.era.europa.eu/era-folder/es-investigations
- Base de datos ERAIL (investigaciones y recomendaciones de seguridad de los organismos nacionales de investigación), exportación en Excel de la ERA: https://www.era.europa.eu/era-folder/accident-investigation
- FRA, *Rail Equipment Accident/Incident Data (Form 54)*, data.transportation.gov (dominio público): https://data.transportation.gov/d/85tf-25kj

### Software
- pandas, NumPy, scikit-learn, LightGBM, iterative-stratification
- PyTorch, Hugging Face Transformers, sentence-transformers
- Captum, SHAP, DiCE (`dice-ml`)
- PyMuPDF, pdfplumber, requests, tqdm, openpyxl
- Anthropic Python SDK (etiquetado asistido)
- matplotlib, seaborn, Jupyter
- Web: Transformers.js (`@huggingface/transformers` 3.5.1, Hugging Face), PDF.js 3.11.174 (Mozilla), fuentes Fraunces, Inter y JetBrains Mono (Google Fonts), GitHub Pages

### Bibliografía
- Adebayo, J. et al. (2018). *Sanity Checks for Saliency Maps*. NeurIPS.
- Sundararajan, M., Taly, A. y Yan, Q. (2017). *Axiomatic Attribution for Deep Networks* (Integrated Gradients). ICML.
- Lundberg, S. y Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS.
- Wang, L. et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672. Modelo `intfloat/multilingual-e5-base` (Hugging Face).
- Sechidis, K., Tsoumakas, G. y Vlahavas, I. (2011). *On the Stratification of Multi-label Data*. ECML PKDD (iterative stratification).
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
- Lundberg, S. et al. (2020). *From local explanations to global understanding with explainable AI for trees* (TreeSHAP). Nature Machine Intelligence.
- Breiman, L. (2001). *Random Forests*. Machine Learning (permutation importance).
- Mothilal, R. K., Sharma, A. y Tan, C. (2020). *Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations* (DiCE). FAT* 2020.
- Saerens, M., Latinne, P. y Decaestecker, C. (2002). *Adjusting the Outputs of a Classifier to New a Priori Probabilities*. Neural Computation (corrección de prior por cambio de etiquetas).
- Efron, B. y Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall (intervalos bootstrap).
