# Anotaciones

A diferencia de `data/`, estas etiquetas se versionan: no se pueden regenerar con un script de descarga.

| Fichero | Contenido | Origen |
|---|---|---|
| `labels_recs_llm.csv` | 613 recomendaciones españolas de ERAIL, categoría principal y secundaria (guía v1, `docs/guia_etiquetado.md`) | Etiquetado asistido por LLM: Claude Opus 5.5 en una sesión interactiva de Claude Code (31/10/2026), aplicando la guía recomendación a recomendación. Reproducible con la API mediante `python -m src.labeling.llm_label --all`. |
| `to_annotate_template.csv` | Plantilla vacía de la muestra estratificada (69 informes, 169 recomendaciones) | `python -m src.labeling.make_sample` |
| `manual_annotation.csv` | La misma muestra con la **anotación manual** (3/11/2026) | Anotación humana con `docs/guia_etiquetado.md` |

Los scripts leen de `data/processed/`. Para restaurar: `cp annotations/labels_recs_llm.csv data/processed/`.
