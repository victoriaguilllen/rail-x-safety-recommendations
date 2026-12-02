# Anotaciones

A diferencia de `data/`, estas etiquetas se versionan: no se pueden regenerar con un script de descarga.

| Fichero | Contenido | Origen |
|---|---|---|
| `labels_recs_llm.csv` | 613 recomendaciones españolas de ERAIL, categoría principal y secundaria (guía v1, `annotations/guia_etiquetado.md`) | Etiquetado asistido por LLM: Claude Opus 5.5 en una sesión interactiva de Claude Code (31/10/2026), aplicando la guía recomendación a recomendación. Reproducible con la API mediante `python -m src.labeling.llm_label --all`. |
| `to_annotate_template.csv` | Plantilla vacía de la muestra estratificada (69 informes, 169 recomendaciones) | `python -m src.labeling.make_sample` |
| `manual_annotation.csv` | La misma muestra con la **anotación manual** (3/11/2026) | Anotación humana con `annotations/guia_etiquetado.md` |
| `llm_report_predictions.csv` | Probabilidad C1-C7 por informe para los 49 informes de test (2016+) y Angrois, con una justificación breve | LLM que lee el informe (Claude Opus 5.5, subagentes de Claude Code, 10/11/2026): 10 subagentes de 5 informes cada uno, con el mismo texto que el modelo (sin recomendaciones, tras corregir la segunda fuga) y la guía sin sus ejemplos (`llm_report_guia_sin_ejemplos.md`; los ejemplos citan recomendaciones de informes de test). Se les prohibió abrir otros ficheros o buscar en internet. Uno de los lotes (ES-5347, ES-5370, ES-5433, ES-5434, ES-5435) avisó de que solo leyó el principio y el final de cada informe (resumen, análisis final y conclusiones). Las predicciones de la primera versión (3/11, con texto que aún tenía la fuga) se perdieron al limpiarse la carpeta temporal. Lo usa `python -m src.text.llm_compare`. |
| `llm_memory_probe_identificacion.csv`, `llm_memory_probe_titulo.csv` | Sondas de memoria: el LLM, sin el texto, dice si recuerda cada informe de test y da probabilidades C1-C7, con solo id + fecha + lugar o con el título ERAIL | Subagentes de Claude Code (Claude Opus 5.5, 10/11/2026), sin acceso a otros ficheros ni a internet. Lo usa `python -m src.text.llm_checks`. |

Los scripts leen de `data/processed/`. Para restaurar: `cp annotations/labels_recs_llm.csv data/processed/`.
