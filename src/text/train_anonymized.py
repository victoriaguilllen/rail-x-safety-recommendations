"""Modelo principal con nombres propios anonimizados: ¿deja de memorizar casos concretos sin perder acierto?

Motivo: la XAI global (IG agregado, src.xai.text_global_ig) mostró que el modelo principal (e5 + LR con pesos
de recencia) usaba como palabras principales de C2, C4, C5 y C6 nombres de casos concretos (Toro, Tardienta,
Briviesca, el tren 25538, Continental Rail). Aquí se anonimizan nombres e identificadores con
src.text.anonymize (léxico construido solo con 2006-2015) y se repite exactamente el protocolo del modelo
principal: (C, tau) por validación temporal de origen móvil sobre 2006-2015 y evaluación en test (2016+).

Regla de adopción, fijada antes de ejecutar (30/11/2026):
    El modelo anonimizado sustituye al principal si su F1 medio de origen móvil es >= el del principal - 0,02.
    El test (2016+) se informa con IC95 bootstrap pareado, pero no decide. Motivo de la tolerancia: el
    objetivo del cambio es que el modelo aprenda por las razones correctas; una pérdida de F1 por debajo de
    0,02 en validación está muy por debajo del ruido (IC95 del test de unos ±0,1).

Uso:
    python -m src.text.train_anonymized        # ~10 min la primera vez (codifica el texto anonimizado)

Salidas:
    data/interim/chunk_embeddings_anon.npz
    reports/text_anon_recency_selection.csv, reports/text_anon_comparison.csv, reports/text_embeddings_anon_test_proba.npy
    models/text_embeddings_anon.joblib         (incluye el léxico para anonimizar informes nuevos)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.labeling.agreement import CATEGORIES
from src.text.anonymize import anonymize, build_lexicon
from src.text.train_baseline import ANGROIS, DATA, metrics, temporal_split
from src.text.train_embeddings import CHUNK_WORDS, ENCODER, doc_vectors, encode_corpus, fit_recent, select_recent
from src.utils.seed import SEED, set_seed

CACHE = Path("data/interim/chunk_embeddings_anon.npz")
MODEL = Path("models/text_embeddings_anon.joblib")
TEST_PROBA = Path("reports/text_embeddings_anon_test_proba.npy")
TOLERANCE = 0.02
N_BOOT = 1000


def anonymized_corpus(full: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    """Texto anonimizado de todos los informes; el léxico se construye solo con 2006-2015 sin Angrois."""
    ref = full[(full["year"] <= 2015) & (full["occurrence_id"] != ANGROIS)]
    lexicon = build_lexicon(ref["text"])
    return full.assign(text=full["text"].map(lambda t: anonymize(t, lexicon))), lexicon


def main() -> None:
    set_seed()
    full = pd.read_parquet(DATA)
    anon, lexicon = anonymized_corpus(full)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    parts = temporal_split(data)
    trval = np.concatenate([parts["train"].index.values, parts["val"].index.values])
    te = parts["test"].index.values
    Y, years = data[CATEGORIES].values, data["year"].values

    emb_o, di_o, _ = encode_corpus(full)
    emb_a, di_a, _ = encode_corpus(anon, CACHE)
    X = {"original": doc_vectors(emb_o, di_o, len(full))[keep],
         "anonimizado": doc_vectors(emb_a, di_a, len(full))[keep]}

    tables, proba, chosen = [], {}, {}
    for name, Xn in X.items():
        C, tau, table = select_recent(Xn[trval], Y[trval], years[trval])
        tables.append(table.assign(texto=name))
        chosen[name] = (C, tau, table["f1_medio"].max())
        model = fit_recent(C, tau, Xn[trval], Y[trval], years[trval])
        proba[name] = model.predict_proba(Xn[te])
        if name == "anonimizado":
            final = model
    pd.concat(tables).to_csv("reports/text_anon_recency_selection.csv", index=False)
    np.save(TEST_PROBA, proba["anonimizado"])

    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(te), len(te)) for _ in range(N_BOOT)]
    f1 = lambda P, i: metrics(Y[te][i], P[i])[0]["f1_macro"]
    rows = []
    for name, P in proba.items():
        s, auc = metrics(Y[te], P)
        b = np.array([f1(P, i) for i in samples])
        rows.append({"texto": name, "C": chosen[name][0], "tau": chosen[name][1],
                     "f1_origen_movil": chosen[name][2], "f1_test": s["f1_macro"],
                     "ic95_inf": np.percentile(b, 2.5), "ic95_sup": np.percentile(b, 97.5),
                     "auc_test": s["roc_auc_macro"], **{f"auc_{c}": v for c, v in auc.items()}})
    d = np.array([f1(proba["anonimizado"], i) - f1(proba["original"], i) for i in samples])
    rows.append({"texto": "anonimizado - original", "f1_test": rows[1]["f1_test"] - rows[0]["f1_test"],
                 "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5),
                 "auc_test": rows[1]["auc_test"] - rows[0]["auc_test"]})
    out = pd.DataFrame(rows)
    out.to_csv("reports/text_anon_comparison.csv", index=False)
    print(out.round(3).to_string(index=False))

    adopt = chosen["anonimizado"][2] >= chosen["original"][2] - TOLERANCE
    print(f"\nRegla de adopción (origen móvil, tolerancia {TOLERANCE}): "
          f"{chosen['anonimizado'][2]:.3f} frente a {chosen['original'][2]:.3f} -> "
          f"{'SE ADOPTA' if adopt else 'NO se adopta'} el modelo anonimizado")
    C, tau, _ = chosen["anonimizado"]
    joblib.dump({"model": final, "encoder": ENCODER, "chunk_words": CHUNK_WORDS, "C": C, "tau": tau,
                 "lexicon": sorted(lexicon), "adoptado": bool(adopt)}, MODEL)


if __name__ == "__main__":
    main()
