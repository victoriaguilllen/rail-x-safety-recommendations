"""¿Cuánto de la recomendación se intuye con los hechos? Modelo de «aviso temprano» frente al modelo principal.

Motivo: una nota de las primeras 24 horas (p. ej. Urda, 28/10/2026) solo cuenta los hechos; el análisis y las
causas llegan con el informe final. No hay pares «nota previa -> recomendación final» con los que entrenar,
pero los informes finales separan sus secciones, así que se puede simular lo que se sabe en cada momento:

- hechos:          resumen + hechos             (lo que se sabe en los primeros días)
- analisis_causas: análisis + causas            (lo que aporta la investigación)
- completo:        resumen + hechos + análisis + causas (modelo principal)

Mismo protocolo que el modelo principal (src.text.train_anonymized): texto anonimizado con el léxico de
2006-2015, embeddings e5-base de fragmentos de 200 palabras, (C, tau) por validación temporal de origen móvil
sobre 2006-2015 y evaluación en test (2016+), con IC95 bootstrap pareado de la diferencia con el completo.
Es un análisis descriptivo: no sustituye al modelo principal.

Si se pasa --nota, se aplica además el modelo de hechos (entrenado con todos los informes, como el de la web)
a ese PDF.

Para la web (--web) se guarda, para cada informe, la probabilidad del modelo de hechos calculada por un modelo
que no lo vio, con la misma asignación que src.web.export_reports (2016+ y Angrois: modelo entrenado con
2006-2015; 2006-2015: las mismas 5 particiones de validación cruzada).

Uso:
    python -m src.text.early_warning [--nota nota-accidente-urda-24h.pdf] [--web]

Salidas:
    data/interim/chunk_embeddings_hechos.npz, data/interim/chunk_embeddings_analisis_anon.npz
    reports/text_early_warning.csv       (F1 y AUC por variante, diferencias con IC95)
    reports/text_early_warning_auc.csv   (AUC por categoría y variante)
    reports/text_early_warning_nota.csv  (con --nota: probabilidades de la nota con el modelo completo y el de hechos)
    reports/web_hechos.json              (con --web; lo incorpora `python -m src.web.export_reports --postproceso`)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from src.labeling.agreement import CATEGORIES
from src.text.anonymize import anonymize
from src.text.clean import clean_recommendations
from src.text.train_anonymized import CACHE as CACHE_FULL
from src.text.train_anonymized import anonymized_corpus
from src.text.train_baseline import ANGROIS, DATA, metrics, temporal_split
from src.text.train_embeddings import doc_vectors, encode_corpus, fit_recent, select_recent
from src.utils.seed import SEED, set_seed

SECTIONS = Path("data/interim/es_sections.jsonl")
VARIANTS = {
    "hechos": (["sec_resumen", "sec_hechos"], Path("data/interim/chunk_embeddings_hechos.npz")),
    "analisis_causas": (["sec_analisis", "sec_causas"], Path("data/interim/chunk_embeddings_analisis_anon.npz")),
}
N_BOOT = 1000
N_FOLDS = 5
WEB_OUT = Path("reports/web_hechos.json")


def section_texts(full: pd.DataFrame, cols: list[str], lexicon: set[str]) -> pd.Series:
    """Texto de las secciones indicadas, con la misma limpieza y anonimización que el modelo principal."""
    sec = pd.read_json(SECTIONS, lines=True).set_index("file")
    raw = sec.reindex(full["file"])[cols].fillna("").agg("\n".join, axis=1).str.strip()
    return pd.Series([anonymize(clean_recommendations(t), lexicon) for t in raw], index=full.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nota", type=Path)
    ap.add_argument("--web", action="store_true")
    args = ap.parse_args()
    set_seed()
    full = pd.read_parquet(DATA)
    anon, lexicon = anonymized_corpus(full)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    parts = temporal_split(data)
    trval = np.concatenate([parts["train"].index.values, parts["val"].index.values])
    te = parts["test"].index.values
    Y, years = data[CATEGORIES].values, data["year"].values

    X, X_full_hechos = {}, None
    emb, di, _ = encode_corpus(anon, CACHE_FULL)
    X["completo"] = doc_vectors(emb, di, len(full))[keep]
    for name, (cols, cache) in VARIANTS.items():
        texts = full.assign(text=section_texts(full, cols, lexicon))
        n_empty = (texts["text"].str.split().str.len() < 50)[keep].sum()
        print(f"{name}: {n_empty} informes con menos de 50 palabras en esas secciones")
        emb, di, _ = encode_corpus(texts, cache)
        Xd = doc_vectors(emb, di, len(full))
        X[name] = Xd[keep]
        if name == "hechos":
            X_full_hechos = Xd

    proba, chosen = {}, {}
    for name, Xn in X.items():
        C, tau, table = select_recent(Xn[trval], Y[trval], years[trval])
        chosen[name] = (C, tau, table["f1_medio"].max())
        proba[name] = fit_recent(C, tau, Xn[trval], Y[trval], years[trval]).predict_proba(Xn[te])

    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(te), len(te)) for _ in range(N_BOOT)]
    f1 = lambda P, i: metrics(Y[te][i], P[i])[0]["f1_macro"]
    auc_m = lambda P, i: metrics(Y[te][i], P[i])[0]["roc_auc_macro"]
    rows, aucs = [], {}
    for name, P in proba.items():
        s, auc = metrics(Y[te], P)
        aucs[name] = auc
        b = np.array([f1(P, i) for i in samples])
        rows.append({"variante": name, "C": chosen[name][0], "tau": chosen[name][1],
                     "f1_origen_movil": chosen[name][2], "f1_test": s["f1_macro"],
                     "ic95_inf": np.percentile(b, 2.5), "ic95_sup": np.percentile(b, 97.5), "auc_test": s["roc_auc_macro"]})
    for name in VARIANTS:
        d = np.array([f1(proba[name], i) - f1(proba["completo"], i) for i in samples])
        da = np.array([auc_m(proba[name], i) - auc_m(proba["completo"], i) for i in samples])
        rows.append({"variante": f"{name} - completo",
                     "f1_test": f1(proba[name], np.arange(len(te))) - f1(proba["completo"], np.arange(len(te))),
                     "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5),
                     "auc_test": np.mean(da), "auc_ic95_inf": np.percentile(da, 2.5), "auc_ic95_sup": np.percentile(da, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv("reports/text_early_warning.csv", index=False)
    pd.DataFrame(aucs).to_csv("reports/text_early_warning_auc.csv")
    print(out.round(3).to_string(index=False))
    print("\nAUC por categoría (test 2016+):")
    print(pd.DataFrame(aucs).round(3).to_string())

    if args.web:
        web_predictions(full, X_full_hechos, *chosen["hechos"][:2])

    if args.nota:
        import fitz
        from sentence_transformers import SentenceTransformer

        from src.text.train_embeddings import CHUNK_WORDS, ENCODER, chunk
        text = anonymize(" ".join(p.get_text() for p in fitz.open(args.nota)), lexicon)
        enc = SentenceTransformer(ENCODER)
        e = enc.encode([f"passage: {c}" for c in chunk(text, CHUNK_WORDS)], normalize_embeddings=True).mean(0, keepdims=True)
        rows = {}
        for name in ("completo", "hechos"):
            C, tau, _ = chosen[name]
            rows[name] = fit_recent(C, tau, X[name], Y, years).predict_proba(e)[0]
        print(f"\nNota {args.nota.name} (modelos entrenados con todos los informes):")
        for name, p in rows.items():
            print(f"  {name:<9}" + "  ".join(f"{c} {v:.0%}" for c, v in zip(CATEGORIES, p)))
        pd.DataFrame(rows, index=CATEGORIES).to_csv("reports/text_early_warning_nota.csv")


def web_predictions(full: pd.DataFrame, X: np.ndarray, C: float, tau) -> None:
    """Probabilidad del modelo de hechos para cada informe, siempre de un modelo que no lo vio."""
    ids, Y, years = full["occurrence_id"].values, full[CATEGORIES].values, full["year"].values
    keep = ids != ANGROIS
    parts = temporal_split(full[keep].reset_index())
    trval = np.flatnonzero(keep)[np.concatenate([parts["train"].index.values, parts["val"].index.values])]
    proba = fit_recent(C, tau, X[trval], Y[trval], years[trval]).predict_proba(X)
    cv = MultilabelStratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for i_tr, i_te in cv.split(X[trval], Y[trval]):
        tr, te = trval[i_tr], trval[i_te]
        proba[te] = fit_recent(C, tau, X[tr], Y[tr], years[tr]).predict_proba(X[te])
    WEB_OUT.write_text(json.dumps({o: [round(float(p), 4) for p in row] for o, row in zip(ids, proba)}))
    print(f"{len(ids)} informes -> {WEB_OUT}")


if __name__ == "__main__":
    main()
