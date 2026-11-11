"""Módulo B, modelo principal: embeddings de fragmentos (sentence-transformers) + regresión logística OvR.

Por qué no fine-tuning completo: con ~260 informes un transformer de 125M parámetros sobreajusta, y los
informes (mediana de miles de palabras) superan los 512 tokens. Aquí:
1. Cada informe se divide en fragmentos de ~200 palabras.
2. Cada fragmento se codifica con un modelo multilingüe congelado (multilingual-e5-base, 768 dimensiones).
3. El informe se representa como la media de sus fragmentos.
4. Regresión logística one-vs-rest con class_weight balanceado (C elegido en validación).
5. Modelo de despliegue (el que se guarda y se explica): entrenado con train + validación (2006-2015) y pesos
   de recencia exp((año - 2015) / tau). C y tau se eligen con validación temporal de origen móvil
   (2006-2010 -> 2011-2012 y 2006-2012 -> 2013-2015), porque las categorías cambian mucho con los años.

La división en fragmentos permite después explicar a nivel de fragmento (oclusión: quitar un fragmento
y medir el cambio de probabilidad) y recuperar informes similares (explicación por ejemplos).

Misma evaluación que el baseline (split temporal + CV estratificada multietiqueta, Angrois excluido).

Uso:
    python -m src.text.train_embeddings

Salidas:
    data/interim/chunk_embeddings.npz  (caché incremental por informe de los embeddings de fragmentos, Angrois incluido)
    reports/text_embeddings_metrics.csv, reports/text_embeddings_auc_per_label.csv
    models/text_embeddings.joblib
"""

import hashlib
from pathlib import Path

import joblib
import numpy as np
import sklearn
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import ANGROIS, DATA, metrics, select_C, temporal_split
from src.utils.seed import SEED, set_seed

ENCODER = "intfloat/multilingual-e5-base"
CHUNK_WORDS = 200
CACHE = Path("data/interim/chunk_embeddings.npz")
DOCS_PER_SAVE = 20
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
# Modelo de despliegue: pesos de recencia y C elegidos con validación temporal de origen móvil
TAU_GRID = [None, 8, 4, 2]           # años; None = sin pesos
C_GRID_RECENT = [0.0003, 0.001, 0.003, 0.01]
ROLLING = [(2010, (2011, 2012)), (2012, (2013, 2015))]   # (entrena hasta, evalúa en): nunca toca 2016+


def chunk(text: str, size: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]


def _text_key(occurrence_id: str, text: str) -> str:
    return f"{occurrence_id}:{hashlib.sha1(text.encode()).hexdigest()[:12]}"


def encode_corpus(data: pd.DataFrame, cache_path: Path = CACHE,
                  encoder_name: str = ENCODER) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Embeddings de todos los fragmentos; devuelve (embeddings, id de informe por fragmento, textos).

    Caché incremental por informe (clave = occurrence_id + hash del texto): si el corpus crece o el proceso
    se corta, solo se codifican los informes que faltan. Se codifica por tandas de informes y se guarda tras
    cada tanda para no acumular memoria (un corte por falta de memoria mató la versión anterior).
    """
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if "keys" in cached:
            cache = dict(zip(cached["keys"], cached["per_doc"]))

    keys = [_text_key(o, t) for o, t in zip(data["occurrence_id"], data["text"])]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    if todo:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        encoder = SentenceTransformer(encoder_name, device=device)
        encoder.max_seq_length = 512
        for start in range(0, len(todo), DOCS_PER_SAVE):
            for i in todo[start:start + DOCS_PER_SAVE]:
                # e5 espera el prefijo "passage: " en los textos a codificar
                parts = [f"passage: {c}" for c in chunk(data["text"].iloc[i])]
                with torch.inference_mode():
                    cache[keys[i]] = encoder.encode(parts, batch_size=8, normalize_embeddings=True)
            if device == "mps":
                torch.mps.empty_cache()
            _save_cache(cache, cache_path)
            print(f"  codificados {min(start + DOCS_PER_SAVE, len(todo))}/{len(todo)} informes nuevos")

    chunks, doc_index, emb = [], [], []
    for i, (k, text) in enumerate(zip(keys, data["text"])):
        parts = chunk(text)
        chunks += parts
        doc_index += [i] * len(parts)
        emb.append(cache[k])
    return np.vstack(emb), np.array(doc_index), chunks


def _save_cache(cache: dict[str, np.ndarray], cache_path: Path) -> None:
    keys = list(cache)
    per_doc = np.empty(len(keys), dtype=object)
    per_doc[:] = [cache[k] for k in keys]
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp, keys=np.array(keys), per_doc=per_doc)
    tmp.replace(cache_path)


def doc_vectors(emb: np.ndarray, doc_index: np.ndarray, n_docs: int) -> np.ndarray:
    return np.vstack([emb[doc_index == i].mean(axis=0) for i in range(n_docs)])


def make_model(C: float):
    return make_pipeline(StandardScaler(), OneVsRestClassifier(
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000)))


def recency_weights(years: np.ndarray, tau) -> np.ndarray:
    """Peso exp((año - año más reciente) / tau): un informe de hace tau años pesa 1/e. tau=None: todos 1."""
    years = np.asarray(years, dtype=float)
    return np.ones(len(years)) if tau is None else np.exp((years - years.max()) / tau)


def fit_recent(C: float, tau, X: np.ndarray, Y: np.ndarray, years: np.ndarray):
    """Mismo pipeline que make_model (escalado + LR OvR), con pesos de recencia en la regresión.

    El escalador se ajusta sin pesos; la estructura del pipeline no cambia, así que la XAI (descomposición
    exacta por fragmentos, IG) funciona igual.
    """
    with sklearn.config_context(enable_metadata_routing=True):
        model = make_pipeline(StandardScaler().set_fit_request(sample_weight=False), OneVsRestClassifier(
            LogisticRegression(C=C, class_weight="balanced", max_iter=5000).set_fit_request(sample_weight=True)))
        return model.fit(X, Y, sample_weight=recency_weights(years, tau))


def select_recent(X: np.ndarray, Y: np.ndarray, years: np.ndarray) -> tuple[float, object, pd.DataFrame]:
    """Elige (C, tau) con validación temporal de origen móvil: entrena hasta 2010 y evalúa 2011-2012; entrena
    hasta 2012 y evalúa 2013-2015. Gana el mejor F1 macro medio. Imita lo que pasa en despliegue (aprender del
    pasado y predecir los años siguientes) sin usar el test (2016+)."""
    rows = []
    for C in C_GRID_RECENT:
        for tau in TAU_GRID:
            f1s = []
            for until, (a, b) in ROLLING:
                tr, ev = years <= until, (years >= a) & (years <= b)
                f1s.append(metrics(Y[ev], fit_recent(C, tau, X[tr], Y[tr], years[tr]).predict_proba(X[ev]))[0]["f1_macro"])
            rows.append({"C": C, "tau": tau, **{f"f1_hasta_{u}": f for (u, _), f in zip(ROLLING, f1s)}, "f1_medio": np.mean(f1s)})
    table = pd.DataFrame(rows)
    best = table.loc[table["f1_medio"].idxmax()]
    tau = None if pd.isna(best["tau"]) else float(best["tau"])
    print(f"Origen móvil: C = {best['C']}, tau = {tau} (F1 medio {best['f1_medio']:.3f})")
    return float(best["C"]), tau, table


def evaluate(X: np.ndarray, data: pd.DataFrame) -> tuple[list[dict], list[dict], np.ndarray, float]:
    """Protocolo completo: C por CV en train+val, split temporal y CV out-of-fold (5 folds)."""
    parts = temporal_split(data)
    idx = {name: part.index.values for name, part in parts.items()}
    Y = data[CATEGORIES].values

    trval = np.concatenate([idx["train"], idx["val"]])
    best_C = select_C(X[trval], Y[trval], make_model, C_GRID)

    rows, auc_rows = [], []
    model = make_model(best_C).fit(X[idx["train"]], Y[idx["train"]])
    for name, ii in idx.items():
        summary, auc = metrics(Y[ii], model.predict_proba(X[ii]))
        rows.append({"evaluacion": "temporal", "split": name, "n": len(ii), **summary})
        auc_rows.append({"evaluacion": "temporal", "split": name, **auc})

    cv = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(Y.shape)
    for fold, (i_tr, i_te) in enumerate(cv.split(X, Y)):
        fold_model = make_model(best_C).fit(X[i_tr], Y[i_tr])
        oof[i_te] = fold_model.predict_proba(X[i_te])
        train_summary, _ = metrics(Y[i_tr], fold_model.predict_proba(X[i_tr]))
        rows.append({"evaluacion": "cv", "split": f"train_fold{fold}", "n": len(i_tr), **train_summary})
    summary, auc = metrics(Y, oof)
    rows.append({"evaluacion": "cv", "split": "out-of-fold", "n": len(Y), **summary})
    auc_rows.append({"evaluacion": "cv", "split": "out-of-fold", **auc})
    return rows, auc_rows, oof, best_C


def main() -> None:
    set_seed()
    full = pd.read_parquet(DATA)
    emb, doc_index, _ = encode_corpus(full)
    X_all = doc_vectors(emb, doc_index, len(full))
    print(f"{len(emb)} fragmentos de {len(full)} informes; vectores {X_all.shape}")

    keep = (full["occurrence_id"] != ANGROIS).values
    data, X = full[keep].reset_index(drop=True), X_all[keep]
    rows, auc_rows, oof, best_C = evaluate(X, data)

    out = pd.DataFrame(rows)
    out.to_csv("reports/text_embeddings_metrics.csv", index=False)
    pd.DataFrame(auc_rows).to_csv("reports/text_embeddings_auc_per_label.csv", index=False)
    np.save("reports/text_embeddings_oof.npy", oof)
    print(out.round(3).to_string(index=False))
    print(pd.DataFrame(auc_rows).round(2).to_string(index=False))

    # Modelo de despliegue: train + validación (2006-2015) con pesos de recencia; (C, tau) por origen móvil.
    # Se evalúa en test (2016+), que no ha intervenido en ninguna decisión.
    parts = temporal_split(data)
    trval = np.concatenate([parts["train"].index.values, parts["val"].index.values])
    te = parts["test"].index.values
    Y, years = data[CATEGORIES].values, data["year"].values
    C_r, tau, table = select_recent(X[trval], Y[trval], years[trval])
    table.to_csv("reports/text_embeddings_recency_selection.csv", index=False)
    final = fit_recent(C_r, tau, X[trval], Y[trval], years[trval])
    p_te = final.predict_proba(X[te])
    np.save("reports/text_embeddings_trva_test_proba.npy", p_te)
    summary, auc = metrics(Y[te], p_te)
    out = pd.concat([out, pd.DataFrame([{"evaluacion": "despliegue (train+val, recencia)", "split": "test", "n": len(te), **summary}])])
    out.to_csv("reports/text_embeddings_metrics.csv", index=False)
    auc_rows.append({"evaluacion": "despliegue (train+val, recencia)", "split": "test", **auc})
    pd.DataFrame(auc_rows).to_csv("reports/text_embeddings_auc_per_label.csv", index=False)
    print(f"Despliegue (train+val, C = {C_r}, tau = {tau}): F1 test {summary['f1_macro']:.3f}, AUC {summary['roc_auc_macro']:.3f}")
    joblib.dump({"model": final, "encoder": ENCODER, "chunk_words": CHUNK_WORDS, "C": C_r, "tau": tau,
                 "C_cv": best_C}, "models/text_embeddings.joblib")


if __name__ == "__main__":
    main()
