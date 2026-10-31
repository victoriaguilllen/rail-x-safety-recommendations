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

Los datos **no se versionan**. Se descargan con los scripts de `src/data/` en `data/raw/` (instrucciones en cada fase).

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
- [ ] Fase 1. Viabilidad del corpus CIAF

## Referencias

### Datos
- Informes finales de la CIAF, alojados por la European Union Agency for Railways (ERA): https://www.era.europa.eu/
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
