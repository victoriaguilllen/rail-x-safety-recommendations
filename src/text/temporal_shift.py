"""Acción derivada de la XAI (sección 7.1): corregir el cambio de distribución temporal del módulo B.

text_insights.py muestra que la prevalencia de las categorías cambia mucho entre épocas (C7 domina 2006-2009;
C5 y C6 dominan desde 2016). El modelo temporal se entrena con 2006-2012, así que hereda los priors de la época
antigua. Se prueban tres correcciones estándar sobre el modelo de embeddings (C fijo, el elegido en
train_embeddings), todas ajustadas solo con train y validación; el test (2016+) se usa únicamente para evaluar:

1. Corrección de prior (label shift; Saerens et al., 2002, versión simple): logit_k += logit(prev_val_k) -
   logit(prev_train_k). Supone que P(texto | categoría) no cambia y solo cambia P(categoría).
2. Pesos de recencia: peso de cada informe de train = exp((año - 2012) / tau), con tau elegido en validación.
3. Umbral por categoría elegido en validación (maximiza F1 de cada categoría) en lugar de 0,5.
4. Combinación de 2 y 3.
5. Reentrenar con train + validación (2006-2015), sin tocar el test: el escenario realista de reentrenar
   periódicamente con los informes más recientes.

Uso:
    python -m src.text.temporal_shift

Salida: reports/text_temporal_shift.csv
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import ANGROIS, DATA, metrics, temporal_split
from src.text.train_embeddings import doc_vectors, encode_corpus, make_model
from src.utils.seed import SEED, set_seed

TAUS = [1, 2, 4, 8]
THRESHOLDS = np.linspace(0.1, 0.9, 17)
N_BOOT = 1000
EPS = 1e-3


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class WeightedOvR:
    """StandardScaler + una regresión logística por categoría con pesos de muestra (equivale a make_model)."""

    def __init__(self, C, weights):
        self.C, self.weights = C, weights

    def fit(self, X, Y):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.models = [LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)
                       .fit(Xs, Y[:, k], sample_weight=self.weights) for k in range(Y.shape[1])]
        return self

    def predict_proba(self, X):
        Xs = self.scaler.transform(X)
        return np.column_stack([m.predict_proba(Xs)[:, 1] for m in self.models])


def fit(X, Y, C, weights=None):
    return WeightedOvR(C, weights).fit(X, Y) if weights is not None else make_model(C).fit(X, Y)


def best_thresholds(Y, P) -> np.ndarray:
    return np.array([max(THRESHOLDS, key=lambda t: f1_score(Y[:, k], P[:, k] >= t, zero_division=0))
                     for k in range(Y.shape[1])])


def f1_at(Y, P, thr) -> float:
    return f1_score(Y, (P >= thr).astype(int), average="macro", zero_division=0)


def main() -> None:
    set_seed()
    full = pd.read_parquet(DATA)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    emb, di, _ = encode_corpus(full)
    X = doc_vectors(emb, di, len(full))[keep]
    Y = data[CATEGORIES].values
    parts = temporal_split(data)
    tr, va, te = (parts[s].index.values for s in ("train", "val", "test"))
    C = joblib.load("models/text_embeddings.joblib")["C_cv"]
    half = np.full(len(CATEGORIES), 0.5)

    base = fit(X[tr], Y[tr], C)
    P = {"base": (base.predict_proba(X[va]), base.predict_proba(X[te]), half)}

    # 1. corrección de prior con la prevalencia de validación
    shift = logit(Y[va].mean(0)) - logit(Y[tr].mean(0))
    P["prior (val)"] = (sigmoid(logit(P["base"][0]) + shift), sigmoid(logit(P["base"][1]) + shift), half)

    # 2. pesos de recencia (tau elegido por F1 macro en validación)
    years = data["year"].values
    scores = {}
    for tau in TAUS:
        w = np.exp((years[tr] - years[tr].max()) / tau)
        m = fit(X[tr], Y[tr], C, w)
        scores[tau] = (f1_at(Y[va], m.predict_proba(X[va]), half), m)
    tau = max(scores, key=lambda t: scores[t][0])
    m_rec = scores[tau][1]
    print(f"Pesos de recencia: F1 val por tau { {t: round(s[0], 3) for t, s in scores.items()} } -> tau = {tau}")
    P[f"recencia (tau={tau})"] = (m_rec.predict_proba(X[va]), m_rec.predict_proba(X[te]), half)

    # 3. umbrales por categoría en validación
    thr = best_thresholds(Y[va], P["base"][0])
    P["umbrales (val)"] = (P["base"][0], P["base"][1], thr)
    thr_rec = best_thresholds(Y[va], P[f"recencia (tau={tau})"][0])
    P["recencia + umbrales"] = (P[f"recencia (tau={tau})"][0], P[f"recencia (tau={tau})"][1], thr_rec)

    # 5. reentrenar con train + validación (2006-2015): el escenario real de reentrenar periódicamente.
    #    No usa etiquetas del test; f1_val no es comparable (validación está dentro del entrenamiento).
    trva = np.concatenate([tr, va])
    m_all = fit(X[trva], Y[trva], C)
    P["reentrenar con train+val"] = (m_all.predict_proba(X[va]), m_all.predict_proba(X[te]), half)

    rng = np.random.default_rng(SEED)
    boot = [rng.integers(0, len(te), len(te)) for _ in range(N_BOOT)]
    base_boot = np.array([f1_at(Y[te][b], P["base"][1][b], half) for b in boot])
    rows = []
    for name, (pva, pte, t) in P.items():
        s_te = metrics(Y[te], pte)[0]
        d = np.array([f1_at(Y[te][b], pte[b], t) for b in boot]) - base_boot
        rows.append({"metodo": name, "f1_val": f1_at(Y[va], pva, t), "f1_test": f1_at(Y[te], pte, t),
                     "roc_auc_test": s_te["roc_auc_macro"],
                     "dif_vs_base": f1_at(Y[te], pte, t) - f1_at(Y[te], P["base"][1], half),
                     "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5),
                     **{f"f1_{c}": f1_score(Y[te][:, k], pte[:, k] >= t[k], zero_division=0) for k, c in enumerate(CATEGORIES)}})
    out = pd.DataFrame(rows)
    out.to_csv("reports/text_temporal_shift.csv", index=False)
    print(f"Prevalencia train {Y[tr].mean(0).round(2)}\n           val   {Y[va].mean(0).round(2)}\n           test  {Y[te].mean(0).round(2)}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
