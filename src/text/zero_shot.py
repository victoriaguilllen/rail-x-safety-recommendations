"""Clasificación sin entrenamiento (zero-shot) con las definiciones de la guía de etiquetado.

Motivación: el modelo supervisado hereda las prevalencias de la época de entrenamiento (2006-2012) y por eso
falla en categorías casi ausentes entonces (C6, SGS). La similitud entre el texto y la definición de cada
categoría no depende de esas prevalencias.

- Prototipo de cada categoría: título + definición de annotations/guia_etiquetado.md (sin los ejemplos en inglés),
  codificado con e5-base y el prefijo "query: ".
- Puntuación de un informe para Ck: media de las k = 5 mayores similitudes coseno entre sus fragmentos y el
  prototipo (la evidencia de una categoría suele estar en pocos fragmentos).

Variantes (misma regla que src/text/improve.py: mejor F1 OOF, desempate con validación; el test no elige):
1. supervisado actual (e5-base, media de fragmentos)
2. zero-shot puro: umbral por categoría elegido en train + validación (no hay entrenamiento de pesos)
3. supervisado + las 7 puntuaciones zero-shot como variables adicionales

Uso:
    python -m src.text.zero_shot

Salida: reports/text_zero_shot.csv
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, roc_auc_score

from src.labeling.agreement import CATEGORIES
from src.text.improve import N_BOOT, run
from src.text.train_baseline import ANGROIS, DATA, metrics, temporal_split
from src.text.train_embeddings import C_GRID, ENCODER, doc_vectors, encode_corpus, make_model
from src.utils.seed import SEED, set_seed

GUIDE = Path("annotations/guia_etiquetado.md")
TOP_K = 5
THRESHOLDS = np.linspace(0.05, 0.95, 19)


def category_definitions() -> dict[str, str]:
    text = GUIDE.read_text(encoding="utf-8")
    out = {}
    for c in CATEGORIES:
        m = re.search(rf"### {c}\. (.+?)\n(.+?)(?=\n- \*|\n### |\Z)", text, re.S)
        out[c] = f"{m.group(1).strip()}. {re.sub(r'[*_]', '', m.group(2)).strip()}"
    return out


def zero_shot_scores(emb: np.ndarray, doc_index: np.ndarray, n_docs: int, prototypes: np.ndarray) -> np.ndarray:
    S = emb @ prototypes.T  # (fragmentos, 7)
    out = np.zeros((n_docs, len(CATEGORIES)))
    for d in range(n_docs):
        s = np.sort(S[doc_index == d], axis=0)[::-1]
        out[d] = s[:TOP_K].mean(axis=0)
    return out


def main() -> None:
    set_seed()
    defs = category_definitions()
    for c, t in defs.items():
        print(f"{c}: {t[:110]}...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proto = SentenceTransformer(ENCODER, device=device).encode([f"query: {t}" for t in defs.values()], normalize_embeddings=True)

    full = pd.read_parquet(DATA)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    parts = temporal_split(data)
    tr, va, te = (parts[s].index.values for s in ("train", "val", "test"))
    trva = np.concatenate([tr, va])
    Y = data[CATEGORIES].values
    emb, di, _ = encode_corpus(full)
    X = doc_vectors(emb, di, len(full))[keep]
    Z = zero_shot_scores(emb, di, len(full), proto)[keep]

    results = {"1. supervisado actual": run("supervisado", X, data, make_model, C_GRID, parts)}

    # 2. zero-shot: las puntuaciones se reescalan a [0, 1] con el rango de train+val y se elige un umbral por
    #    categoría en train+val (para OOF se usa el mismo umbral: no hay pesos que ajustar por fold)
    lo, hi = Z[trva].min(0), Z[trva].max(0)
    P = np.clip((Z - lo) / (hi - lo), 0, 1)
    thr = np.array([max(THRESHOLDS, key=lambda t: f1_score(Y[trva, k], P[trva, k] >= t, zero_division=0))
                    for k in range(len(CATEGORIES))])
    shift = 0.5 - thr  # desplaza para que el umbral elegido caiga en 0,5 (metrics usa 0,5)
    Pz = np.clip(P + shift, 0, 1)
    results["2. zero-shot (definiciones de la guía)"] = {"C": "-", "val": Pz[va], "test": Pz[te], "oof": Pz}
    print("AUC zero-shot por categoría (todo el corpus):",
          {c: round(roc_auc_score(Y[:, k], Z[:, k]), 2) for k, c in enumerate(CATEGORIES)})

    results["3. supervisado + puntuaciones zero-shot"] = run("sup+zs", np.hstack([X, Z * 10]), data, make_model, C_GRID, parts)

    rng = np.random.default_rng(SEED)
    boot = [rng.integers(0, len(te), len(te)) for _ in range(N_BOOT)]
    f1 = lambda Yt, P_: metrics(Yt, P_)[0]["f1_macro"]
    base = results["1. supervisado actual"]["test"]
    rows = []
    for name, r in results.items():
        d = np.array([f1(Y[te][b], r["test"][b]) - f1(Y[te][b], base[b]) for b in boot])
        per_cat = {f"auc_test_{c}": roc_auc_score(Y[te][:, k], r["test"][:, k]) for k, c in enumerate(CATEGORIES)}
        rows.append({"variante": name, "C": r["C"], "f1_oof": f1(Y, r["oof"]), "f1_val": f1(Y[va], r["val"]),
                     "f1_test": f1(Y[te], r["test"]), "auc_test": metrics(Y[te], r["test"])[0]["roc_auc_macro"],
                     "dif_test_ic95": f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]", **per_cat})
    out = pd.DataFrame(rows)
    out.to_csv("reports/text_zero_shot.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
