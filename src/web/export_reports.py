"""Exporta el análisis completo de cada informe del corpus para la web (site/data/informes/<id>.json).

Cada informe lo analiza un modelo que NO lo ha visto:
- Informes de test (2016+) y Angrois: el modelo principal (entrenado con 2006-2015).
- Informes de 2006-2015: validación cruzada de 5 particiones (MultilabelStratifiedKFold). Cada informe lo
  analiza un modelo entrenado, con el mismo protocolo que el principal (C, tau y pesos de recencia), con
  los informes de 2006-2015 de las otras 4 particiones.

Para cada informe:
- Texto en fragmentos de 200 palabras, tal y como los leyó el modelo (nombres anonimizados), y a la vez con
  los nombres originales para mostrarlo legible (src.text.anonymize.anonymize_aligned). Sección de cada
  fragmento (resumen, hechos, análisis, causas) cuando se puede reconstruir.
- Contribución exacta de cada fragmento a cada categoría, centrada en el fragmento medio de entrenamiento
  del modelo que lo analiza: logit_k = b_k + sum_i contrib_ik (ver src/xai/text_local.py).
- Integrated Gradients por palabra en el fragmento que más empuja cada categoría relevante (predicha o
  emitida); para los ejemplos, también SHAP y LIME (de site/data/examples.json).
- Recomendaciones emitidas, con el texto en español del PDF, y para cada una los fragmentos del informe más
  parecidos (recuperación por similitud e5 "query" -> "passage": no es una explicación del modelo).
- Informes más parecidos (coseno entre vectores de informe), segunda opinión del LLM cuando existe y
  reiteraciones explícitas de recomendaciones anteriores.

Uso:
    python -m src.web.export_reports            # ~1 h la primera vez (IG); después usa la caché
    python -m src.web.export_reports --sin-ig   # sin IG (para probar la web)
    python -m src.web.export_reports --postproceso   # solo enlaces a los PDF y vectores de similitud

Salidas: site/data/informes/<id>.json, site/data/indice.json, site/data/similitud.bin (vector medio + vectores
centrados y normalizados, en el orden del índice), data/interim/web_ig_cache.json
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sentence_transformers import SentenceTransformer

from src.labeling.agreement import CATEGORIES
from src.text.anonymize import anonymize, anonymize_aligned
from src.text.build_dataset import INPUT_SECTIONS
from src.text.clean import clean_recommendations
from src.text.train_anonymized import CACHE as ANON_CACHE
from src.text.train_baseline import ANGROIS, DATA, temporal_split
from src.text.train_embeddings import CHUNK_WORDS, ENCODER, doc_vectors, encode_corpus, fit_recent
from src.utils.seed import SEED, set_seed
from src.web.titles import load_places, spanish_title
from src.xai.text_insights import SECTIONS, split_recommendations
from src.xai.text_local import TextExplainer
from src.web.word_attributions import WordAttributions

MAIN_MODEL = "models/text_embeddings_anon.joblib"
OUT = Path("site/data/informes")
INDEX = Path("site/data/indice.json")
IG_CACHE = Path("data/interim/web_ig_cache.json")
IG_STEPS = 50
N_FOLDS = 5
HECHOS = Path("reports/web_hechos.json")
N_SIMILAR = 6
SECTION_NAMES = {"sec_resumen": "resumen", "sec_hechos": "hechos", "sec_analisis": "análisis", "sec_causas": "causas"}


def r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def linear(model) -> tuple[np.ndarray, np.ndarray]:
    scaler, ovr = model.steps[0][1], model.steps[1][1]
    W = np.vstack([e.coef_[0] for e in ovr.estimators_]) / scaler.scale_
    b = np.array([e.intercept_[0] for e in ovr.estimators_]) - W @ scaler.mean_
    return W, b


def section_of_chunks(file: str, sections: pd.DataFrame, shown_words: list[str]) -> list[str] | None:
    """Sección de cada fragmento, contando las palabras de cada sección limpia. None si no cuadra.

    Los fragmentos se cortan sobre las palabras anonimizadas; varios nombres seguidos cuentan como una sola
    (NOMBRE), así que la posición de cada fragmento se pasa a palabras originales con shown_words.
    """
    if file not in sections.index:
        return None
    row = sections.loc[file]
    bounds, total = [], 0
    for col in INPUT_SECTIONS:
        text = row.get(col)
        n = len(clean_recommendations(text).split()) if isinstance(text, str) else 0
        if n:
            bounds.append((total, total + n, SECTION_NAMES[col]))
            total += n
    original_pos = np.concatenate([[0], np.cumsum([len(w.split()) for w in shown_words])])
    if total != original_pos[-1]:
        return None
    starts = [original_pos[s] for s in range(0, len(shown_words), CHUNK_WORDS)]
    return [next(name for a, b, name in bounds if a <= s < b) for s in starts]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sin-ig", action="store_true")
    parser.add_argument("--postproceso", action="store_true")
    args = parser.parse_args()
    if args.postproceso:
        postprocess()
        return
    set_seed()
    OUT.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MAIN_MODEL)
    lexicon = set(bundle["lexicon"])
    full = pd.read_parquet(DATA)
    anon = full.assign(text=full["text"].map(lambda t: anonymize(t, lexicon)))
    emb, doc_index, chunks = encode_corpus(anon, ANON_CACHE)
    X = doc_vectors(emb, doc_index, len(full))
    Y = full[CATEGORIES].values
    years = full["year"].values
    ids = full["occurrence_id"].values

    # --- quién analiza cada informe -------------------------------------------------------------------------
    keep = ids != ANGROIS
    parts = temporal_split(full[keep].reset_index())
    trval = np.flatnonzero(keep)[np.concatenate([parts["train"].index.values, parts["val"].index.values])]
    assigned: dict[int, str] = {i: "principal" for i in range(len(full)) if i not in set(trval)}
    models = {"principal": (bundle["model"], trval)}
    cv = MultilabelStratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (i_tr, i_te) in enumerate(cv.split(X[trval], Y[trval])):
        tr = trval[i_tr]
        models[f"pliegue {f + 1}"] = (fit_recent(bundle["C"], bundle["tau"], X[tr], Y[tr], years[tr]), tr)
        for i in trval[i_te]:
            assigned[i] = f"pliegue {f + 1}"
    lin = {}
    for name, (model, tr) in models.items():
        W, b = linear(model)
        e_bar = emb[np.isin(doc_index, tr)].mean(axis=0)
        lin[name] = (W, b + W @ e_bar, e_bar, model)

    # --- textos de apoyo --------------------------------------------------------------------------------------
    places = load_places()
    from src.labeling.make_sample import load_spanish_recommendations
    erail = load_spanish_recommendations()
    labels_recs = pd.read_csv("data/processed/labels_recs.csv").set_index("rec_id")["label_main"]
    titles = erail.drop_duplicates("occurrence_id").set_index("occurrence_id")["Title"]
    sections = pd.read_json(SECTIONS, lines=True).set_index("file")
    llm = pd.read_csv("annotations/llm_report_predictions.csv").set_index("occurrence_id")
    reiter = pd.read_csv("reports/text_explicit_reiterations.csv")
    examples = {e["id"]: e for e in json.loads(Path("site/data/examples.json").read_text())}

    # recomendaciones en español y su evidencia en el informe (similitud query -> passage)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = SentenceTransformer(ENCODER, device=device)
    recs_es = {}
    for i, row in full.iterrows():
        sec = sections["sec_recomendaciones"].get(row["file"]) if row["file"] in sections.index else None
        texts = split_recommendations(sec)
        if not texts:
            continue
        q = encoder.encode([f"query: {anonymize(t, lexicon)}" for t in texts], normalize_embeddings=True, batch_size=16)
        ch = emb[doc_index == i]
        sims = q @ ch.T
        rec_ids = sorted(erail.loc[erail["occurrence_id"] == row["occurrence_id"], "rec_id"])
        cats = [labels_recs.get(x) for x in rec_ids] if len(rec_ids) == len(texts) else [None] * len(texts)
        recs_es[i] = [{"texto": t, "cat": c if isinstance(c, str) and c in CATEGORIES else None,
                       "evidencia": [[int(j), r(sims[k, j], 3)] for j in np.argsort(-sims[k])[:2]]}
                      for k, (t, c) in enumerate(zip(texts, cats))]

    # informes parecidos (vectores de informe del modelo principal)
    # centrados en el informe medio: sin centrar, todos los coseno salen ~0,99 (anisotropía de e5)
    V = X - X.mean(axis=0)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    S = V @ V.T

    # --- IG por palabra (con caché) ---------------------------------------------------------------------------
    cache = json.loads(IG_CACHE.read_text()) if IG_CACHE.exists() else {}
    ex = None if args.sin_ig else TextExplainer(MAIN_MODEL)

    index_rows = []
    for i in range(len(full)):
        oid, name = ids[i], assigned[i]
        W, b, e_bar, model = lin[name]
        rows = np.flatnonzero(doc_index == i)
        n = len(rows)
        contrib = (emb[rows] - e_bar) @ W.T / n
        proba = 1 / (1 + np.exp(-(b + contrib.sum(axis=0))))
        assert np.allclose(proba, model.predict_proba(X[[i]])[0], atol=1e-4), oid

        anon_words, shown_words = anonymize_aligned(full["text"].iloc[i], lexicon)
        assert anon_words == anon["text"].iloc[i].split()
        chunk_list = []
        for c, s in enumerate(range(0, len(anon_words), CHUNK_WORDS)):
            a, w = anon_words[s:s + CHUNK_WORDS], shown_words[s:s + CHUNK_WORDS]
            assert " ".join(a) == chunks[rows[c]], (oid, c)
            chunk_list.append({"w": w, "m": [j for j, (x, y) in enumerate(zip(a, w)) if x != y]})
        secs = section_of_chunks(full["file"].iloc[i], sections, shown_words)

        # IG en el fragmento que más empuja cada categoría predicha o emitida
        ig = {}
        relevant = [k for k in range(len(CATEGORIES)) if proba[k] >= 0.5 or Y[i, k]]
        exm = examples.get(oid)
        for k in relevant:
            cat = CATEGORIES[k]
            top = int(contrib[:, k].argmax())
            key = f"{oid}|{name}|{cat}|{top}"
            if key not in cache and ex is not None:
                ex.W = W
                df = ex.integrated_gradients(chunks[rows[top]], cat, n_steps=IG_STEPS)
                vals, delta = _ig_words(ex, chunks[rows[top]], df)
                cache[key] = {"chunk": top, "ig": [r(v, 5) for v in vals], "delta": r(delta)}
                if len(cache) % 20 == 0:
                    IG_CACHE.write_text(json.dumps(cache))
                    print(f"  IG: {len(cache)} fragmentos")
            if key in cache:
                ig[cat] = dict(cache[key])
                if exm and name == "principal" and cat in exm["ig"] and exm["ig"][cat]["chunk"] == top and "shap" in exm["ig"][cat]:
                    ig[cat] |= {x: exm["ig"][cat][x] for x in ("shap", "lime", "agree")}

        sim_order = [j for j in np.argsort(-S[i]) if j != i][:N_SIMILAR]
        title = spanish_title(titles.get(oid, ""), places.get(oid))
        split = "angrois" if oid == ANGROIS else ("test" if years[i] >= 2016 else "entrenamiento")
        llm_row = llm.loc[oid] if oid in llm.index else None
        report = {
            "id": oid, "year": int(years[i]), "title": title, "split": split, "model": name,
            "labels": [c for c in CATEGORIES if full[c].iloc[i]],
            "proba": [r(p) for p in proba], "b": [r(x, 5) for x in b],
            "chunks": chunk_list, "sections": secs, "contrib": np.round(contrib, 5).tolist(),
            "ig": ig,
            "recs": recs_es.get(i, []),
            "similar": [{"id": ids[j], "year": int(years[j]), "title": spanish_title(titles.get(ids[j], ""), places.get(ids[j])),
                         "labels": [c for c in CATEGORIES if full[c].iloc[j]], "sim": r(S[i, j], 3)} for j in sim_order],
            "llm": None if llm_row is None else {"proba": [r(llm_row[c], 2) for c in CATEGORIES],
                                                  "justificacion": str(llm_row["justificacion"])},
            "reiteraciones": reiter.loc[reiter["occurrence_id"] == oid, ["tipo", "referencias_citadas", "texto"]]
                                   .fillna("").to_dict("records"),
        }
        (OUT / f"{oid}.json").write_text(json.dumps(report, ensure_ascii=False))
        index_rows.append({"id": oid, "year": int(years[i]), "title": title, "split": split, "model": name,
                           "labels": report["labels"], "proba": report["proba"], "n_words": len(anon_words),
                           "n_recs": len(report["recs"]), "reiteraciones": len(report["reiteraciones"])})
        print(f"{oid} ({name}): {n} fragmentos, IG en {len(ig)} categorías")

    if not args.sin_ig:
        IG_CACHE.write_text(json.dumps(cache))
    INDEX.write_text(json.dumps(index_rows, ensure_ascii=False))
    print(f"\n{len(index_rows)} informes -> {OUT}")
    postprocess()


GENERIC_PLACE = {"linea", "paso", "nivel", "clase", "estacion", "apeadero", "cerca", "entre", "estaciones", "madrid", "barcelona",
                 "valencia", "sevilla", "zaragoza", "plena", "via", "senal", "salida", "aguja", "cambiador", "ancho", "bifurcacion",
                 "playa", "maniobras", "apartadero", "tunel", "viaducto", "rio", "sobre", "los", "las", "del", "san", "santa"}


def place_keys(lugar: str | None) -> set[str]:
    """Nombres de lugar de un título (estación, apeadero, municipio) para encontrar sucesos en el mismo sitio.

    Se descartan las líneas ("Línea Madrid - Hendaya"), los PK y las provincias (entre paréntesis): dos
    accidentes en la misma línea no están en el mismo lugar.
    """
    import unicodedata
    if not isinstance(lugar, str) or lugar.lower().startswith("línea"):
        return set()
    text = re.sub(r"\([^)]*\)|PK [\d.,+/]+|l[ií]nea [^,]*", " ", lugar.split(",")[0] if not lugar.lower().startswith("paso") else lugar)
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    parts = re.split(r"\b(?:estacion(?:es)? de|apeadero de|cerca de(?: la estacion de)?|entre(?: las estaciones de| los apeaderos de)?|y|e|paso a nivel clase \w|en)\b", text)
    keys = set()
    for part in parts:
        words = [w for w in re.findall(r"[a-z0-9'-]+", part) if w not in GENERIC_PLACE and len(w) > 2]
        if words:
            keys.add(" ".join(words))
    return keys


def audit_layer(full: pd.DataFrame, index: list[dict]) -> dict[str, dict]:
    """Capa de auditoría (no es el modelo): motivos para no recomendar, mismo lugar y propuestas sin registrar."""
    from src.web.audit_reasons import audit_reasons, justified_categories
    sections = pd.read_json(SECTIONS, lines=True).set_index("file")
    places = load_places()
    keys = {x["id"]: place_keys(places.get(x["id"])) for x in index}
    by_id = {x["id"]: x for x in index}
    out = {}
    for _, row in full.iterrows():
        oid = row["occurrence_id"]
        has = bool(row[CATEGORIES].sum())
        sec = sections["sec_recomendaciones"].get(row["file"]) if row["file"] in sections.index else None
        reasons = audit_reasons(sec if isinstance(sec, str) else "", has)
        same = sorted((o for o, k in keys.items() if o != oid and keys[oid] & k), key=lambda o: by_id[o]["year"])
        out[oid] = {**reasons, "justificadas": justified_categories(reasons, has), "sin_recomendaciones": not has,
                    "mismo_lugar": [{"id": o, "year": by_id[o]["year"], "title": by_id[o]["title"], "labels": by_id[o]["labels"]} for o in same]}
    return out


def postprocess() -> None:
    """Enlace al PDF de la ERA, capa de auditoría y vectores para buscar informes parecidos en el navegador."""
    bundle = joblib.load(MAIN_MODEL)
    lexicon = set(bundle["lexicon"])
    full = pd.read_parquet(DATA)
    anon = full.assign(text=full["text"].map(lambda t: anonymize(t, lexicon)))
    emb, doc_index, _ = encode_corpus(anon, ANON_CACHE)
    X = doc_vectors(emb, doc_index, len(full))
    mean = X.mean(axis=0)
    V = (X - mean) / np.linalg.norm(X - mean, axis=1, keepdims=True)
    index = json.loads(INDEX.read_text())
    order = {oid: i for i, oid in enumerate(full["occurrence_id"])}
    np.concatenate([mean, V[[order[x["id"]] for x in index]].ravel()]).astype("<f4").tofile("site/data/similitud.bin")
    urls = pd.read_csv("data/interim/es_corpus_index.csv").assign(
        file=lambda d: d["local_path"].map(lambda p: Path(p).stem)).set_index("file")["url"]
    url_of = {oid: urls.get(f) for oid, f in zip(full["occurrence_id"], full["file"])}
    audit = audit_layer(full, index)
    # modelo de «aviso temprano» (solo resumen + hechos), de src.text.early_warning --web
    hechos = json.loads(HECHOS.read_text()) if HECHOS.exists() else {}
    for x in index:
        x["url"] = url_of.get(x["id"])
        a = audit[x["id"]]
        x["justificadas"] = a["justificadas"]
        x["sin_recomendaciones"] = a["sin_recomendaciones"]
        x["motivo"] = sorted({m["tipo"] for m in a["motivos"]})
        x["propuesta_sin_registrar"] = a["propuesta_sin_registrar"]
        x["mismo_lugar"] = len(a["mismo_lugar"])
        x["hechos"] = hechos.get(x["id"])
        path = OUT / f"{x['id']}.json"
        report = json.loads(path.read_text())
        report["url"] = x["url"]
        report["auditoria"] = a
        report["hechos"] = x["hechos"]
        path.write_text(json.dumps(report, ensure_ascii=False))
    INDEX.write_text(json.dumps(index, ensure_ascii=False))
    print(f"Postproceso: {sum(bool(x['url']) for x in index)} enlaces a PDF, similitud.bin ({len(index)} informes); "
          f"{sum(bool(x['justificadas']) for x in index)} informes con motivos para no recomendar, "
          f"{sum(x['propuesta_sin_registrar'] for x in index)} propuestas sin registrar, "
          f"{sum(x['mismo_lugar'] > 0 for x in index)} con otro suceso en el mismo lugar")


def _ig_words(ex: TextExplainer, text: str, df: pd.DataFrame) -> tuple[np.ndarray, float]:
    """IG por token -> por palabra separada por espacios (misma alineación que WordAttributions.ig)."""
    words, owner = WordAttributions.char_to_word(text)
    enc = ex.tokenizer("passage: " + text, truncation=True, max_length=512, return_offsets_mapping=True)
    assert len(enc["input_ids"]) == len(df)
    vals = WordAttributions.to_words(enc["offset_mapping"], df["ig"].values, owner, len(words), len("passage: "))
    return vals, df.attrs["convergence_delta"]


if __name__ == "__main__":
    main()
