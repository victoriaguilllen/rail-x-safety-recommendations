"""Exporta los modelos, ejemplos y resultados que usa la web estática de site/ (GitHub Pages).

La web reproduce en el navegador el modelo de texto (módulo B) y su explicación:
- TF-IDF + LR: vocabulario, idf, coeficientes e interceptos (modelo final entrenado con 2006-2015).
- Embeddings (modelo principal desde el 30/11/2026: texto con nombres propios anonimizados, ver
  src/text/train_anonymized.py; el léxico se exporta a lexicon.json y site/engine.js anonimiza igual que Python,
  paridad comprobada en los 299 textos): pesos W (7 x 768) y constante b ya combinados con el StandardScaler, de forma que
      logit_k = b_k + W_k · media(fragmentos)
  y la contribución del fragmento i es W_k · (e_i - ē) / n, con ē el fragmento medio del entrenamiento (la
  descomposición exacta de src/xai/text_local.py, centrada para que el signo sea legible).
  El navegador codifica los fragmentos con Xenova/multilingual-e5-base en fp16, que da las mismas
  probabilidades que sentence-transformers (diferencia máxima 0,000 en 3 informes; la versión int8 se desvía
  hasta 0,18 y por eso no se usa).
- Vectores de todos los informes del corpus (para la explicación por ejemplos) y sus recomendaciones de ERAIL.
- Informes de ejemplo: Angrois (excluido del entrenamiento) y informes del test temporal (2016+), que el
  modelo final no ha visto. Para cada uno se precalcula Integrated Gradients por palabra en el fragmento que
  más empuja cada categoría (IG necesita gradientes del transformer y no se calcula en el navegador).

Selección de ejemplos (automática, para no elegir a mano los que salen bien): para cada categoría, el informe
de test con esa categoría real y mayor probabilidad (acierto) y, además, el falso positivo y el falso
negativo más claros del test.

Uso:
    python -m src.web.export_site

Salida: site/data/*.json, site/data/*.bin (Float32, little-endian), site/img/*.png
(los casos FRA, con src.web.export_fra)
"""

import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.labeling.agreement import CATEGORIES
from src.labeling.make_sample import load_spanish_recommendations
from src.text.train_baseline import ANGROIS, DATA, temporal_split
from src.text.train_baseline import make_model as make_tfidf_model
from src.text.train_embeddings import CHUNK_WORDS, fit_recent

from src.xai.text_global import CATEGORY_NAMES
from src.xai.text_local import TextExplainer
from src.web.titles import load_places, spanish_title
from src.web.word_attributions import WordAttributions

MAIN_MODEL = "models/text_embeddings_anon.joblib"
OUT = Path("site/data")
IMG = Path("site/img")
REPORTS = Path("reports")
FIGURES = ["text_category_evolution.png", "text_deletion.png", "text_ig_shap_convergence.png", "angrois_chunks.png",
           "fra_shap_honesto.png", "fra_shap_fuga.png", "fra_shap_dependence_speed_trackclass.png", "fra_deletion.png",
           "consistency_heatmap.png", "ciaf_reports_per_year.png", "text_baseline_terms_C6.png"]
IG_STEPS = 50
SHAP_EVALS = 500
LIME_SAMPLES = 500


def r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def write_bin(path: Path, *arrays: np.ndarray) -> None:
    np.concatenate([np.asarray(a, dtype="<f4").ravel() for a in arrays]).tofile(path)


def pick_examples(data: pd.DataFrame, proba: np.ndarray) -> list[str]:
    te = temporal_split(data)["test"].index.values
    Y = data[CATEGORIES].values
    chosen = [ANGROIS]
    for k, _ in enumerate(CATEGORIES):
        pos = [i for i in te if Y[i, k] == 1]
        if pos:
            chosen.append(data["occurrence_id"].iloc[max(pos, key=lambda i: proba[i, k])])
    fp = max(((i, k) for i in te for k in range(len(CATEGORIES)) if Y[i, k] == 0), key=lambda t: proba[t])
    fn = min(((i, k) for i in te for k in range(len(CATEGORIES)) if Y[i, k] == 1), key=lambda t: proba[t])
    chosen += [data["occurrence_id"].iloc[fp[0]], data["occurrence_id"].iloc[fn[0]]]
    return list(dict.fromkeys(chosen))


def csv_records(name: str) -> list[dict]:
    df = pd.read_csv(REPORTS / name)
    return json.loads(df.to_json(orient="records", double_precision=4))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ig", action="store_true", help="sin Integrated Gradients (solo para probar la web)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    ex = TextExplainer(MAIN_MODEL)
    data = ex.data                         # texto anonimizado (el que ve el modelo principal)
    raw_text = pd.read_parquet(DATA)["text"]  # texto original, para el TF-IDF (entrenado sin anonimizar)
    (OUT / "lexicon.json").write_text(json.dumps(joblib.load(MAIN_MODEL)["lexicon"], ensure_ascii=False))
    n_docs = len(data)

    # --- corpus: metadatos, recomendaciones y vectores normalizados ------------------------------------
    recs = load_spanish_recommendations()
    labels = pd.read_csv("data/processed/labels_recs.csv")[["rec_id", "label_main", "label_secondary", "source"]]
    recs = recs.merge(labels, on="rec_id", how="left")
    titles = recs.drop_duplicates("occurrence_id").set_index("occurrence_id")["Title"]
    places = load_places()  # títulos de ERAIL en inglés -> español (src/web/titles.py)
    proba_all = ex.pipe.predict_proba(ex.doc_vecs)
    years = data["year"].values
    corpus = []
    for i, row in data.iterrows():
        rr = recs[recs["occurrence_id"] == row["occurrence_id"]].sort_values("rec_id")
        corpus.append({
            "id": row["occurrence_id"], "year": int(row["year"]), "title": spanish_title(titles.get(row["occurrence_id"], ""), places.get(row["occurrence_id"])),
            "labels": [c for c in CATEGORIES if row[c]],
            "split": "angrois" if row["occurrence_id"] == ANGROIS else
                     ("train" if years[i] <= 2012 else "val" if years[i] <= 2015 else "test"),
            "recs": [{"id": x.rec_id, "text": str(x.text), "cat": x.label_main if isinstance(x.label_main, str) else None}
                     for x in rr.itertuples()],
        })
    vecs = ex.doc_vecs / np.linalg.norm(ex.doc_vecs, axis=1, keepdims=True)
    write_bin(OUT / "corpus_vecs.bin", vecs)
    (OUT / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False))

    # --- modelo de embeddings ----------------------------------------------------------------------------
    # Línea base de la descomposición: el fragmento medio del entrenamiento (2006-2015). Con ella
    #   logit_k = b'_k + sum_i W_k · (e_i - ē) / n,   b'_k = b_k + W_k · ē
    # sigue siendo exacta, y el signo de cada fragmento se lee como «más o menos que un fragmento típico».
    # Sin centrar, en informes largos casi todos los fragmentos salen negativos y el mapa no informa.
    train_docs = np.flatnonzero((data["year"] <= 2015).values & (data["occurrence_id"] != ANGROIS).values)
    e_bar = ex.emb[np.isin(ex.doc_index, train_docs)].mean(axis=0)
    b_centered = ex.b + ex.W @ e_bar
    write_bin(OUT / "model_emb.bin", ex.W, b_centered, e_bar)

    # --- modelo TF-IDF -----------------------------------------------------------------------------------
    tfidf_pipe = joblib.load("models/text_baseline.joblib")
    vec, ovr = tfidf_pipe.steps[0][1], tfidf_pipe.steps[1][1]
    vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    coef = np.vstack([e.coef_[0] for e in ovr.estimators_])
    intercept = np.array([e.intercept_[0] for e in ovr.estimators_])
    (OUT / "tfidf_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    write_bin(OUT / "tfidf.bin", vec.idf_, coef, intercept)
    # comprobación para la web: probabilidades TF-IDF de los ejemplos (el JS las compara con las suyas)

    # --- ejemplos -----------------------------------------------------------------------------------------
    ids = pick_examples(data, proba_all)
    attributions = WordAttributions(ex, e_bar)
    examples = []
    for oid in ids:
        d = ex.doc_id(oid)
        cc = ex.chunk_contributions(oid)
        contrib = cc[CATEGORIES].values - (ex.W @ e_bar) / len(cc)  # centrado respecto al fragmento medio
        ig = {}
        wa = attributions if not args.no_ig else None
        explain_cats = {c for k, c in enumerate(CATEGORIES) if proba_all[d, k] >= 0.5 or data[c].iloc[d]}
        for k, c in enumerate(CATEGORIES if wa else []):
            top = int(contrib[:, k].argmax())
            text = cc["texto"].iloc[top]
            ig_w, delta = wa.ig(text, c, IG_STEPS)
            entry = {"chunk": top, "delta": r(delta), "ig": [r(v, 5) for v in ig_w]}
            if c in explain_cats:  # SHAP y LIME (más caros) solo en las categorías predichas o reales
                sh, li = wa.shap(text, c, SHAP_EVALS), wa.lime(text, c, LIME_SAMPLES)
                entry |= {"shap": [r(v, 5) for v in sh], "lime": [r(v, 5) for v in li],
                          "agree": {"ig_shap": wa.agreement(ig_w, sh), "ig_lime": wa.agreement(ig_w, li),
                                    "shap_lime": wa.agreement(sh, li)}}
            ig[c] = entry
            print(f"  {oid} {c}: fragmento {top}, delta IG {delta:.3f}" + (f", rho IG-SHAP {entry['agree']['ig_shap']['spearman']:.2f}, IG-LIME {entry['agree']['ig_lime']['spearman']:.2f}" if "agree" in entry else ""))
        examples.append({
            "id": oid, "chunks": cc["texto"].tolist(), "contrib": np.round(contrib, 5).tolist(),
            "proba_emb": [r(p) for p in proba_all[d]],
            "proba_tfidf": [r(p) for p in tfidf_pipe.predict_proba([raw_text.iloc[d]])[0]],
            "ig": ig,
        })
        print(f"{oid}: {len(cc)} fragmentos; descomposición exacta, error {ex.check_decomposition(oid):.1e}")
    (OUT / "examples.json").write_text(json.dumps(examples, ensure_ascii=False))

    # --- modelos entrenados con todos los informes (2006-2026, sin Angrois) para analizar informes subidos --
    # La evaluación honesta sigue siendo la temporal; estos modelos solo se usan con textos nuevos.
    keep = (data["occurrence_id"] != ANGROIS).values
    Y_all = data.loc[keep, CATEGORIES].values
    bundle = joblib.load(MAIN_MODEL)
    full = fit_recent(bundle["C"], bundle.get("tau"), ex.doc_vecs[keep], Y_all, data.loc[keep, "year"].values)
    scaler, ovr_f = full.steps[0][1], full.steps[1][1]
    W_f = np.vstack([e.coef_[0] for e in ovr_f.estimators_]) / scaler.scale_
    b_f = np.array([e.intercept_[0] for e in ovr_f.estimators_]) - W_f @ scaler.mean_
    e_bar_f = ex.emb[np.isin(ex.doc_index, np.flatnonzero(keep))].mean(axis=0)
    write_bin(OUT / "model_emb_full.bin", W_f, b_f + W_f @ e_bar_f, e_bar_f)
    tf_full = make_tfidf_model(ovr.estimator.C).fit(raw_text[keep], Y_all)
    vec_f, ovr_tf = tf_full.steps[0][1], tf_full.steps[1][1]
    (OUT / "tfidf_full_vocab.json").write_text(json.dumps(sorted(vec_f.vocabulary_, key=vec_f.vocabulary_.get), ensure_ascii=False))
    write_bin(OUT / "tfidf_full.bin", vec_f.idf_, np.vstack([e.coef_[0] for e in ovr_tf.estimators_]),
              np.array([e.intercept_[0] for e in ovr_tf.estimators_]))
    print(f"Modelos con todos los informes: {keep.sum()} informes")

    # Los casos FRA se exportan con src.web.export_fra en otro proceso: LightGBM y PyTorch cargan cada uno su
    # libomp y juntos en el mismo proceso dan un segfault en macOS.

    # --- resultados globales -------------------------------------------------------------------------------
    top_terms = pd.read_csv(REPORTS / "text_baseline_top_terms.csv")
    ig_words_global = pd.read_csv(REPORTS / "text_embeddings_top_words_anon.csv")
    ig_words_before = pd.read_csv(REPORTS / "text_embeddings_top_words.csv")
    anon_cmp = pd.read_csv(REPORTS / "text_anon_comparison.csv")
    principal = anon_cmp[anon_cmp["texto"] == "anonimizado"].iloc[0]
    results = {
        "categories": [{"code": c, "name": CATEGORY_NAMES[c]} for c in CATEGORIES],
        "chunk_words": CHUNK_WORDS,
        "n_reports": int((data["occurrence_id"] != ANGROIS).sum()),
        "kappa": csv_records("kappa.csv"),
        "model_comparison": csv_records("text_model_comparison.csv"),
        "emb_auc": csv_records("text_embeddings_auc_per_label.csv"),
        "emb_metrics": csv_records("text_embeddings_metrics.csv"),
        "llm_comparison": csv_records("text_llm_comparison.csv") if (REPORTS / "text_llm_comparison.csv").exists() else [],
        "tfidf_metrics": csv_records("text_baseline_metrics.csv"),
        "evolution": csv_records("text_category_evolution.csv"),
        "temporal_shift": csv_records("text_temporal_shift.csv"),
        "masking": csv_records("text_masking_before_after.csv"),
        "sanity": csv_records("text_sanity_anon.csv"),
        "sanity_tokens": csv_records("text_sanity_tokens_anon.csv"),
        "principal": {"f1_test": r(principal["f1_test"]), "auc_test": r(principal["auc_test"]),
                      "auc": {c: r(principal[f"auc_{c}"]) for c in CATEGORIES}},
        "anon_comparison": csv_records("text_anon_comparison.csv"),
        "memorization": csv_records("text_global_memorization.csv") + csv_records("text_global_memorization_anon.csv"),
        "ig_top_words_before": json.loads(ig_words_before.to_json(orient="records", double_precision=4)),
        "convergence": csv_records("text_ig_shap_convergence.csv"),
        "top_terms": json.loads(top_terms.to_json(orient="records", double_precision=4)),
        "ig_top_words": json.loads(ig_words_global.to_json(orient="records", double_precision=4)),
        "reiterations": csv_records("text_explicit_reiterations.csv"),
        "gaps": csv_records("text_gaps.csv")[:30],
        "fra_metrics": csv_records("fra_metrics.csv"),
        "fra_sanity": csv_records("fra_sanity.csv"),
        "consistency": csv_records("consistency_metrics.csv"),
        "recurrent_families": csv_records("text_recurrent_families_es.csv")[:8],
        "gaps_top": json.loads(pd.read_csv(REPORTS / "text_gaps.csv").groupby("categoria").head(2)
                               .to_json(orient="records", double_precision=3)),
        "examples": ids,
    }
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False))
    for f in FIGURES:
        if (REPORTS / "figures" / f).exists():
            shutil.copy(REPORTS / "figures" / f, IMG / f)
    size = sum(p.stat().st_size for p in OUT.iterdir()) / 1e6
    print(f"\n{len(examples)} ejemplos, {n_docs} informes en el corpus, {len(vocab)} términos TF-IDF -> {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
