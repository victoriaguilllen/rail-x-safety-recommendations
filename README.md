# RAIL-X: del accidente a la recomendación de seguridad

Proyecto final de **Explainable Artificial Intelligence** (Universidad Pontificia Comillas, 2026/2027).

Sistema explicable que analiza informes de investigación de accidentes ferroviarios (CIAF, España) y predice qué categorías de recomendación de seguridad se derivan de sus hallazgos. Extensión tabular con los microdatos de accidentes de la FRA (EE. UU.). La especificación completa está en [`rail-x-proyecto.md`](rail-x-proyecto.md).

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

Documentación técnica: [`docs/datos.md`](docs/datos.md) (fuentes y hallazgos), [`docs/fra_variables.md`](docs/fra_variables.md) (fuga en FRA), [`docs/guia_etiquetado.md`](docs/guia_etiquetado.md).

## Estructura

```
data/        raw/ (descargas), interim/ (texto extraído), processed/ (dataset y etiquetas)
docs/        guía de etiquetado
src/         data/, labeling/, text/, tabular/, xai/, utils/
notebooks/   análisis comentados
reports/     figures/
models/      modelos entrenados (no versionado)
```

## Estado

- [x] Fase 0. Preparación del repositorio
- [ ] Fase 1. Viabilidad del corpus CIAF (en curso: descarga, extracción y segmentación)
- [ ] Fase 2. Etiquetado (preparado: guía en borrador, muestra, scripts)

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

### Bibliografía
- Adebayo, J. et al. (2018). *Sanity Checks for Saliency Maps*. NeurIPS.
