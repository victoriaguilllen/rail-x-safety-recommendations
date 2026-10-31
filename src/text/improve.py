"""Intentos de mejora del modelo de texto (módulo B), con selección honesta.

Regla de decisión fijada ANTES de mirar el test: gana la variante con mejor F1 macro out-of-fold (CV de 5
folds, sin Angrois); en caso de empate (< 0,01) decide el F1 de validación temporal. El test temporal (2016+)
se informa para todas, pero no se usa para elegir: probar muchas variantes y quedarse con la mejor en test
inflaría el resultado.

Variantes:
1. embeddings e5-base, media de fragmentos (modelo actual)
2. TF-IDF + LR (baseline actual)
3. conjunto: media de probabilidades de 1 y 2
4. embeddings solo de análisis + causas (donde están los hallazgos), sin resumen ni hechos
5. pooling media + máximo de los fragmentos (1.536 dimensiones)
6. encoder más grande: multilingual-e5-large (1.024 dimensiones), media de fragmentos
7. conjunto de 6 + TF-IDF

Uso:
    python -m src.text.improve            # la primera vez codifica con e5-large (~30 min)

Salida: reports/text_improve.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import ANGROIS, DATA, metrics, select_C, temporal_split
from src.text.train_baseline import C_GRID as C_GRID_TFIDF
from src.text.train_baseline import make_model as tfidf_model
from src.text.train_embeddings import C_GRID, doc_vectors, encode_corpus
from src.text.train_embeddings import make_model as emb_model
from src.utils.seed import SEED, set_seed

SECTIONS = Path("data/interim/es_sections.jsonl")
CACHE_ANALYSIS = Path("data/interim/chunk_embeddings_analisis.npz")
CACHE_LARGE = Path("data/interim/chunk_embeddings_e5large.npz")
LARGE = "intfloat/multilingual-e5-large"
N_BOOT = 1000


def run(name: str, X, data: pd.DataFrame, factory, grid, parts) -> dict:
    """C por CV en train+val; probabilidades de validación y test (modelo entrenado en train) y OOF."""
    take = (lambda A, i: A.iloc[i]) if hasattr(X, "iloc") else (lambda A, i: A[i])
    Y = data[CATEGORIES].values
    tr, va, te = (parts[s].index.values for s in ("train", "val", "test"))
    trva = np.concatenate([tr, va])
    C = select_C(take(X, trva), Y[trva], factory, grid)
    m = factory(C).fit(take(X, tr), Y[tr])
    oof = np.zeros(Y.shape)
    for i_tr, i_te in MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(Y)), Y):
        oof[i_te] = factory(C).fit(take(X, i_tr), Y[i_tr]).predict_proba(take(X, i_te))
    print(f"  {name}: C = {C}")
    return {"C": C, "val": m.predict_proba(take(X, va)), "test": m.predict_proba(take(X, te)), "oof": oof}


def ensemble(a: dict, b: dict) -> dict:
    return {"C": f"{a['C']} / {b['C']}", **{k: (a[k] + b[k]) / 2 for k in ("val", "test", "oof")}}


def mean_max(emb: np.ndarray, doc_index: np.ndarray, n: int) -> np.ndarray:
    return np.vstack([np.concatenate([emb[doc_index == i].mean(0), emb[doc_index == i].max(0)]) for i in range(n)])


def main() -> None:
    set_seed()
    full = pd.read_parquet(DATA)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    parts = temporal_split(data)
    Y = data[CATEGORIES].values
    va, te = parts["val"].index.values, parts["test"].index.values

    results = {}
    emb, di, _ = encode_corpus(full)
    X_base = doc_vectors(emb, di, len(full))[keep]
    results["1. embeddings e5-base (actual)"] = run("e5-base", X_base, data, emb_model, C_GRID, parts)
    results["2. TF-IDF (actual)"] = run("tfidf", data["text"], data, tfidf_model, C_GRID_TFIDF, parts)
    results["3. conjunto e5-base + TF-IDF"] = ensemble(results["1. embeddings e5-base (actual)"], results["2. TF-IDF (actual)"])

    sec = pd.read_json(SECTIONS, lines=True)[["file", "sec_analisis", "sec_causas"]]
    analysis = full[["file"]].merge(sec, on="file", how="left")
    analysis_text = (analysis["sec_analisis"].fillna("") + "\n" + analysis["sec_causas"].fillna("")).str.strip()
    analysis_text = analysis_text.where(analysis_text.str.split().str.len() > 50, full["text"])  # sin análisis: todo
    emb_a, di_a, _ = encode_corpus(full.assign(text=analysis_text.values), CACHE_ANALYSIS)
    results["4. e5-base solo análisis + causas"] = run("análisis", doc_vectors(emb_a, di_a, len(full))[keep],
                                                       data, emb_model, C_GRID, parts)

    results["5. e5-base media + máximo"] = run("media+max", mean_max(emb, di, len(full))[keep], data, emb_model, C_GRID, parts)

    emb_l, di_l, _ = encode_corpus(full, CACHE_LARGE, LARGE)
    results["6. e5-large"] = run("e5-large", doc_vectors(emb_l, di_l, len(full))[keep], data, emb_model, C_GRID, parts)
    results["7. conjunto e5-large + TF-IDF"] = ensemble(results["6. e5-large"], results["2. TF-IDF (actual)"])

    rng = np.random.default_rng(SEED)
    boot = [rng.integers(0, len(te), len(te)) for _ in range(N_BOOT)]
    f1 = lambda Yt, P: metrics(Yt, P)[0]["f1_macro"]
    base_test = results["1. embeddings e5-base (actual)"]["test"]
    rows = []
    for name, r in results.items():
        d = np.array([f1(Y[te][b], r["test"][b]) - f1(Y[te][b], base_test[b]) for b in boot])
        rows.append({"variante": name, "C": r["C"], "f1_oof": f1(Y, r["oof"]), "auc_oof": metrics(Y, r["oof"])[0]["roc_auc_macro"],
                     "f1_val": f1(Y[va], r["val"]), "f1_test": f1(Y[te], r["test"]),
                     "auc_test": metrics(Y[te], r["test"])[0]["roc_auc_macro"],
                     "dif_test_vs_actual_ic95": f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"})
    out = pd.DataFrame(rows)
    best_oof = out["f1_oof"].max()
    tied = out[out["f1_oof"] >= best_oof - 0.01]
    winner = tied.loc[tied["f1_val"].idxmax(), "variante"]
    out["elegida"] = out["variante"] == winner
    out.to_csv("reports/text_improve.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"\nElegida por la regla (OOF, desempate con validación): {winner}")


if __name__ == "__main__":
    main()
