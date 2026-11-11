"""Incertidumbre del test temporal (49 informes): IC95 bootstrap del F1 macro y diferencia pareada entre modelos.

Con tan pocos informes de test, diferencias de F1 de ~0,1 pueden ser ruido. Este script da el intervalo de
cada modelo y el de la diferencia (bootstrap pareado: se remuestrean los mismos informes para ambos).
Los modelos se entrenan en train (2006-2012) con el C elegido por train_baseline / train_embeddings.

Uso:
    python -m src.text.compare_models

Salida: reports/text_model_comparison.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.labeling.agreement import CATEGORIES
from src.text.mask_shortcuts import mask
from src.text.train_baseline import ANGROIS, DATA, metrics, temporal_split
from src.text.train_baseline import make_model as tfidf_model
from src.text.train_embeddings import doc_vectors, encode_corpus
from src.text.train_embeddings import make_model as emb_model
from src.utils.seed import SEED

N_BOOT = 1000
MASKED_CACHE = Path("data/interim/chunk_embeddings_masked.npz")


def main() -> None:
    full = pd.read_parquet(DATA)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    parts = temporal_split(data)
    tr, te = parts["train"].index.values, parts["test"].index.values
    Y = data[CATEGORIES].values

    C_tfidf = joblib.load("models/text_baseline.joblib").steps[1][1].estimator.C
    C_emb = joblib.load("models/text_embeddings.joblib")["C_cv"]
    emb, di, _ = encode_corpus(full)
    X = doc_vectors(emb, di, len(full))[keep]

    proba = {
        "tfidf": tfidf_model(C_tfidf).fit(data["text"].iloc[tr], Y[tr]).predict_proba(data["text"].iloc[te]),
        "tfidf_enmascarado": tfidf_model(C_tfidf).fit(data["text"].iloc[tr].map(mask), Y[tr])
                                                  .predict_proba(data["text"].iloc[te].map(mask)),
        "embeddings": emb_model(C_emb).fit(X[tr], Y[tr]).predict_proba(X[te]),
    }
    if MASKED_CACHE.exists():  # lo genera mask_shortcuts --embeddings
        emb_m, di_m, _ = encode_corpus(full.assign(text=full["text"].map(mask)), MASKED_CACHE)
        Xm = doc_vectors(emb_m, di_m, len(full))[keep]
        proba["embeddings_enmascarado"] = emb_model(C_emb).fit(Xm[tr], Y[tr]).predict_proba(Xm[te])

    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(te), len(te)) for _ in range(N_BOOT)]
    f1 = lambda P, i: metrics(Y[te][i], P[i])[0]["f1_macro"]
    boot = {name: np.array([f1(P, i) for i in samples]) for name, P in proba.items()}

    rows = []
    for name, P in proba.items():
        rows.append({"comparacion": name, "f1_test": f1(P, np.arange(len(te))),
                     "ic95_inf": np.percentile(boot[name], 2.5), "ic95_sup": np.percentile(boot[name], 97.5)})
    for a, b in [("embeddings", "tfidf"), ("tfidf_enmascarado", "tfidf"), ("embeddings_enmascarado", "embeddings")]:
        if a in boot:
            d = boot[a] - boot[b]
            rows.append({"comparacion": f"{a} - {b}", "f1_test": rows[list(proba).index(a)]["f1_test"] - rows[list(proba).index(b)]["f1_test"],
                         "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5), "p_dif_le_0": (d <= 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv("reports/text_model_comparison.csv", index=False)
    print(f"Test temporal: {len(te)} informes; C TF-IDF = {C_tfidf}, C embeddings = {C_emb}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
