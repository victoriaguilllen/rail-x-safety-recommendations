#!/usr/bin/env bash
# Reproduce todo el proyecto RAIL-X desde cero: descargas, dataset, modelos, XAI y notebooks.
# Tiempo aproximado en un portátil (Apple Silicon, sin GPU dedicada): 3-4 horas, la mayor parte
# en descargas con pausas (ERA) y en los checks por token de SHAP/IG.
#
# Uso:
#   bash reproducir.sh            # todo
#   bash reproducir.sh --rapido   # sin los pasos lentos (convergencia de SHAP, IG agregado, enmascarado con embeddings)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
RAPIDO=${1:-}
step() { echo; echo "==> $*"; "$PY" -W ignore -m "$@"; }

# --- Fase 1: datos -----------------------------------------------------------------------------
step src.data.download_ciaf                 # ERAIL + 376 PDFs CIAF (~30 min, pausas por el límite de la ERA)
step src.data.match_erail
step src.data.extract_text
step src.data.segment
step src.data.inventory_pdfs
step src.data.download_fra                  # FRA Form 54 (~250 MB)

# --- Fase 2: etiquetas (versionadas en annotations/; regenerarlas requiere ANTHROPIC_API_KEY) -----
mkdir -p data/processed
cp annotations/labels_recs_llm.csv data/processed/
cp annotations/manual_annotation.csv data/processed/to_annotate.csv   # anotación manual (169 recomendaciones)
step src.labeling.agreement                 # kappa y labels.csv si hay anotación manual; si no, avisa y sigue

# --- Fase 3-4: módulo B (texto CIAF) -------------------------------------------------------------
step src.text.build_dataset
"$PY" -m pytest -q -k "recomendaciones or angrois"   # sin fuga de las recomendaciones ni Angrois en train
step src.text.train_baseline
step src.text.train_embeddings              # la primera vez codifica ~6.400 fragmentos (~10 min)
step src.xai.text_global
step src.text.mask_shortcuts
step src.text.compare_models
step src.text.temporal_shift
step src.xai.text_sanity                    # ~15 min
step src.xai.text_insights
if [ "$RAPIDO" != "--rapido" ]; then
  step src.text.mask_shortcuts --embeddings # recodifica el texto enmascarado (~10 min)
  step src.text.compare_models              # repetir para incluir embeddings enmascarados
  step src.xai.text_sanity --shap-convergence   # ~40 min
  step src.xai.text_global_ig               # ~15 min
  step src.text.train_anonymized            # nombres anonimizados (~10 min la primera vez)
  step src.xai.text_global_ig --anonimizado # ~15 min
  step src.xai.text_sanity --anonimizado    # ~15 min
  step src.text.early_warning --web         # solo hechos frente al informe completo (~20 min la primera vez)
  step src.text.improve                     # variantes del modelo de texto (~30 min la primera vez)
  step src.text.zero_shot
  step src.text.finetune                    # BETO (~25 min con MPS)
fi
step src.text.llm_compare                   # predicciones del LLM versionadas en annotations/
step src.text.llm_checks                    # criterio compartido y memoria del LLM

# --- Fase 6: módulo A (FRA tabular) ------------------------------------------------------------------
step src.tabular.train_fra
step src.xai.fra_shap
step src.xai.fra_sanity
step src.xai.fra_counterfactuals
step src.tabular.remove_context
step src.xai.fra_stability
step src.tabular.improve_fra

# --- Fase 7: puente ------------------------------------------------------------------------------------
step src.xai.consistency

# --- Web (site/, GitHub Pages) -----------------------------------------------------------------------
step src.web.export_site                    # modelos, ejemplos con IG y resultados para la web (~10 min)
step src.web.export_reports                 # análisis por informe y capa de auditoría (~1 h la primera vez)
step src.report.figures                     # figuras del informe (report/figures)

# --- Notebooks ---------------------------------------------------------------------------------------
for nb in notebooks/0*.ipynb; do
  echo; echo "==> $nb"
  "$PY" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$nb"
done
echo; echo "==> tests"; "$PY" -m pytest -q
echo; echo "Listo. Resultados en reports/ y notebooks/."
