"""Comparación en test (2016+) del modelo principal con un LLM que lee el informe y con el fine-tuning de BETO.

LLM: Claude Opus 5.5 en sesiones de Claude Code (subagentes, 3/11/2026), leyendo el mismo texto que el modelo
(resumen + hechos + análisis + causas, sin recomendaciones) con la guía de etiquetado sin sus ejemplos (los
ejemplos citan recomendaciones reales de informes de test). Da una probabilidad por categoría. Sus
predicciones están versionadas en annotations/llm_report_predictions.csv (no se pueden regenerar con un
script determinista; el procedimiento y las instrucciones están en annotations/README.md).

Limitaciones de la comparación:
- El LLM no se entrena con los informes de la CIAF, así que no sufre el cambio de etiquetas en el tiempo,
  pero puede conocer informes publicados en su entrenamiento (contaminación no descartable).
- Las etiquetas de la mayoría de informes las puso el mismo tipo de LLM a partir del texto de las
  recomendaciones: puede compartir criterio con el etiquetador (en la muestra manual el acuerdo es 0,92).
- Sin explicaciones verificables: no hay IG, SHAP ni descomposición exacta; su justificación es texto.

Uso:
    python -m src.text.llm_compare

Salida: reports/text_llm_comparison.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.labeling.agreement import CATEGORIES
from src.text.improve import N_BOOT, run
from src.text.train_baseline import ANGROIS, DATA, metrics, temporal_split
from src.text.train_baseline import C_GRID as C_GRID_TFIDF
from src.text.train_baseline import make_model as tfidf_model
from src.text.train_embeddings import C_GRID, doc_vectors, encode_corpus
from src.text.train_embeddings import make_model as emb_model
from src.utils.seed import SEED, set_seed

LLM = Path("annotations/llm_report_predictions.csv")
BETO = Path("reports/text_finetune_test_proba.npy")
OUT = Path("reports/text_llm_comparison.csv")


def main() -> None:
    set_seed()
    full = pd.read_parquet(DATA)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    parts = temporal_split(data)
    te = parts["test"].index.values
    Y = data[CATEGORIES].values

    emb, di, _ = encode_corpus(full)
    models = {"e5-base + LR (principal)": run("e5", doc_vectors(emb, di, len(full))[keep], data, emb_model, C_GRID, parts)["test"],
              "TF-IDF + LR (baseline)": run("tfidf", data["text"], data, tfidf_model, C_GRID_TFIDF, parts)["test"]}
    if BETO.exists():
        models["BETO fine-tuning"] = np.load(BETO)
    llm = pd.read_csv(LLM).set_index("occurrence_id")
    ids = data["occurrence_id"].iloc[te]
    missing = sorted(set(ids) - set(llm.index))
    if missing:
        print(f"Faltan predicciones del LLM para {len(missing)} informes: {missing}")
    models["LLM (Claude Opus 5.5) leyendo el informe"] = llm.reindex(ids)[CATEGORIES].fillna(0).values

    boot = [np.random.default_rng(SEED + i).integers(0, len(te), len(te)) for i in range(N_BOOT)]
    f1 = lambda Yt, P: metrics(Yt, P)[0]["f1_macro"]
    base = models["e5-base + LR (principal)"]
    rows = []
    for name, P in models.items():
        s, auc = metrics(Y[te], P)
        d = np.array([f1(Y[te][b], P[b]) - f1(Y[te][b], base[b]) for b in boot])
        rows.append({"modelo": name, "f1_macro": s["f1_macro"], "f1_micro": s["f1_micro"], "roc_auc_macro": s["roc_auc_macro"],
                     "hamming": s["hamming"], "dif_vs_e5": d.mean(), "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5),
                     **{f"f1_{c}": metrics(Y[te][:, [k]], P[:, [k]])[0]["f1_macro"] for k, c in enumerate(CATEGORIES)},
                     **{f"auc_{c}": auc[c] for c in CATEGORIES}})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.round(3).to_string(index=False))

    if ANGROIS in llm.index:
        real = full.loc[full["occurrence_id"] == ANGROIS, CATEGORIES].iloc[0]
        print("\nAngrois, LLM:", {c: f"{llm.loc[ANGROIS, c]:.2f}{' *' if real[c] else ''}" for c in CATEGORIES}, "(* = real)")


if __name__ == "__main__":
    main()
