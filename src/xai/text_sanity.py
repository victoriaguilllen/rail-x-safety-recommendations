"""Sanity checks y evaluación de las explicaciones del módulo B (sección 6.4 de la especificación).

Modelo explicado: embeddings e5 de fragmentos + regresión logística (models/text_embeddings.joblib).

A. Nivel fragmento (contribución exacta, ver text_local.py). Quitar fragmentos = recalcular la media de los
   que quedan, sin recodificar, así que se puede evaluar en todos los informes de test.
   1. Fidelidad (deletion): quitar fragmentos de mayor a menor contribución frente a quitarlos al azar y medir
      la caída de probabilidad de la categoría predicha. También el contrafactual mínimo: cuántos
      fragmentos hay que quitar para que la categoría deje de predecirse (p < 0,5).
   2. Randomización de etiquetas: reentrenar con las filas de Y barajadas. Las contribuciones deberían
      dejar de parecerse a las originales (Spearman ~0) y el modelo perder rendimiento.
   3. Estabilidad: modelos de 5 folds x 3 semillas de CV; Spearman entre los rankings de fragmentos que dan.
B. Nivel token (Integrated Gradients) sobre una muestra de fragmentos:
   4. Randomización de parámetros en cascada (Adebayo et al., 2018): reinicializar las capas superiores del
      encoder y medir la correlación de IG con la original. Si no baja, IG no depende del modelo.
   5. IG frente a SHAP (Spearman y solapamiento del top-10).
   6. Fidelidad por token: borrar los k tokens con más IG frente a k al azar y medir la caída de f_k.

   7. Convergencia de SHAP: acuerdo IG-SHAP con 500, 2000 y 6000 evaluaciones (--shap-convergence).

Uso:
    python -m src.xai.text_sanity            # todo (la parte B tarda ~10-15 min en CPU)
    python -m src.xai.text_sanity --shap-convergence
    python -m src.xai.text_sanity --skip-tokens
    python -m src.xai.text_sanity --anonimizado      # mismo análisis sobre el modelo anonimizado (sufijo _anon)

Salidas: reports/text_sanity.csv, reports/text_sanity_tokens.csv, reports/text_ig_shap_convergence.csv, reports/text_counterfactual_chunks.csv,
         reports/figures/text_deletion.png
"""

import argparse
import copy

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from scipy.stats import spearmanr

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import ANGROIS, SPLITS, metrics
from src.text.train_embeddings import make_model
from src.utils.seed import SEED, set_seed
from src.xai.text_local import TextExplainer

FRACTIONS = np.linspace(0, 0.5, 11)  # fracción de fragmentos eliminados
N_RANDOM = 20                         # repeticiones del borrado aleatorio
N_TOKEN_SAMPLES = 8
IG_STEPS = 150
SHAP_BUDGETS = (500, 2000, 6000)


def linear_params(pipe) -> tuple[np.ndarray, np.ndarray]:
    """Pesos (k, 768) e intercepto (k,) del pipeline StandardScaler + LR expresados sobre el vector crudo."""
    scaler, ovr = pipe.steps[0][1], pipe.steps[1][1]
    W = np.vstack([e.coef_[0] for e in ovr.estimators_]) / scaler.scale_
    b = np.array([e.intercept_[0] for e in ovr.estimators_]) - W @ scaler.mean_
    return W, b


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def proba_without(E: np.ndarray, keep: np.ndarray, w: np.ndarray, b: float) -> float:
    """Probabilidad de una categoría usando solo los fragmentos `keep` (media de sus embeddings)."""
    return float(sigmoid(b + E[keep].mean(axis=0) @ w))


# ---------------------------------------------------------------------------------------------
# A. Nivel fragmento
# ---------------------------------------------------------------------------------------------
def deletion(ex: TextExplainer, docs: list[int], W, b, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, flips = [], []
    for d in docs:
        rows = np.flatnonzero(ex.doc_index == d)
        E, n = ex.emb[rows], len(rows)
        if n < 4:
            continue
        p0 = sigmoid(b + E.mean(axis=0) @ W.T)
        for k in np.flatnonzero(p0 >= 0.5):  # categorías predichas
            order = np.argsort(-(E @ W[k]))   # contribución del fragmento (el 1/n es común a todos)
            for f in FRACTIONS:
                m = int(round(f * n))
                top = proba_without(E, np.sort(order[m:]), W[k], b[k])
                rand = np.mean([proba_without(E, rng.permutation(n)[m:], W[k], b[k]) for _ in range(N_RANDOM)])
                curves.append({"doc": d, "cat": CATEGORIES[k], "frac": f, "top": top, "random": rand})
            # contrafactual mínimo: quitar los fragmentos más contribuyentes hasta bajar de 0,5
            needed = next((m for m in range(1, n) if proba_without(E, order[m:], W[k], b[k]) < 0.5), None)
            flips.append({"doc": d, "cat": CATEGORIES[k], "n_chunks": n, "p0": p0[k],
                          "chunks_to_flip": needed, "frac_to_flip": needed / n if needed else np.nan})
    return pd.DataFrame(curves), pd.DataFrame(flips)


def contribution_rankings(ex: TextExplainer, docs: list[int], W) -> list[np.ndarray]:
    """Por cada informe y categoría, el vector de contribuciones de sus fragmentos (para Spearman)."""
    out = []
    for d in docs:
        E = ex.emb[ex.doc_index == d]
        if len(E) >= 4:
            out += list((E @ W.T).T)  # k vectores de longitud n
    return out


def mean_spearman(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    return float(np.nanmean([spearmanr(x, y)[0] for x, y in zip(a, b)]))


def label_randomization(ex, X, Y, docs, best_C, W_ref, rng) -> dict:
    Y_shuf = Y[rng.permutation(len(Y))]
    W_shuf, _ = linear_params(make_model(best_C).fit(X, Y_shuf))
    # rendimiento con etiquetas barajadas: CV out-of-fold
    cv = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(Y.shape)
    for i_tr, i_te in cv.split(X, Y_shuf):
        oof[i_te] = make_model(best_C).fit(X[i_tr], Y_shuf[i_tr]).predict_proba(X[i_te])
    f1_shuf = metrics(Y_shuf, oof)[0]["f1_macro"]
    rho = mean_spearman(contribution_rankings(ex, docs, W_ref), contribution_rankings(ex, docs, W_shuf))
    return {"spearman_vs_original": rho, "f1_oof_shuffled": f1_shuf}


def stability(ex, X, Y, docs, best_C) -> dict:
    """Modelos de 5 folds x 3 semillas: correlación media entre pares de sus rankings de fragmentos."""
    rankings = []
    for seed in (SEED, SEED + 1, SEED + 2):
        cv = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for i_tr, _ in cv.split(X, Y):
            W, _ = linear_params(make_model(best_C).fit(X[i_tr], Y[i_tr]))
            rankings.append(contribution_rankings(ex, docs, W))
    pairs = [mean_spearman(rankings[i], rankings[j]) for i in range(len(rankings)) for j in range(i + 1, len(rankings))]
    return {"spearman_mean": float(np.mean(pairs)), "spearman_min": float(np.min(pairs)), "n_models": len(rankings)}


# ---------------------------------------------------------------------------------------------
# B. Nivel token
# ---------------------------------------------------------------------------------------------
def ig_values(ex: TextExplainer, text: str, cat: str) -> np.ndarray:
    ig = ex.integrated_gradients(text, cat, n_steps=IG_STEPS)
    return ig["ig"].values


def randomized_encoder(ex: TextExplainer, n_top_layers: int):
    """Copia del encoder con las `n_top_layers` capas superiores reinicializadas."""
    model = copy.deepcopy(ex.hf)
    layers = model.encoder.layer
    for layer in layers[len(layers) - n_top_layers:]:
        for module in layer.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    return model.eval()


def token_deletion(ex: TextExplainer, text: str, cat: str, ig: np.ndarray, k_frac: float, rng) -> dict:
    """Borra el k_frac de tokens con más IG (o al azar) y mide f_k = W_k · e(texto)."""
    k = CATEGORIES.index(cat)
    enc = ex.tokenizer(f"passage: {text}", truncation=True, max_length=512)
    ids = np.array(enc["input_ids"])
    n_prefix = len(ex.tokenizer("passage:", add_special_tokens=False)["input_ids"])
    content = np.arange(1 + n_prefix, len(ids) - 1)  # sin <s>, prefijo ni </s>
    m = max(1, int(k_frac * len(content)))

    def f(drop):
        kept = np.setdiff1d(np.arange(len(ids)), drop)
        t = torch.tensor(ids[kept]).unsqueeze(0)
        with torch.no_grad():
            return float(ex._forward(t, torch.ones_like(t), k))

    top = content[np.argsort(-ig[content])[:m]]
    rand = [f(rng.choice(content, m, replace=False)) for _ in range(5)]
    return {"f_full": f(np.array([], dtype=int)), "f_del_top": f(top), "f_del_random": float(np.mean(rand))}


def token_checks(ex: TextExplainer, docs: list[int], rng) -> pd.DataFrame:
    rows = []
    sample = rng.choice(docs, N_TOKEN_SAMPLES, replace=False)
    original_hf = ex.hf
    for d in sample:
        oid = ex.data["occurrence_id"].iloc[d]
        cat = ex.predict(oid).idxmax()
        text = ex.chunk_contributions(oid).sort_values(cat, ascending=False)["texto"].iloc[0]
        ig0 = ig_values(ex, text, cat)
        row = {"occurrence_id": oid, "cat": cat, "n_tokens": len(ig0)}
        for n_layers in (1, 4, 12):
            ex.hf = randomized_encoder(ex, n_layers)
            row[f"rho_random_top{n_layers}"] = spearmanr(ig0, ig_values(ex, text, cat))[0]
            ex.hf = original_hf
        cmp = ex.ig_vs_shap(text, cat)
        row.update({"rho_ig_shap": cmp["spearman"], "top10_overlap_ig_shap": cmp["top10_overlap"],
                    "ig_delta": cmp["ig_delta"]})
        row.update(token_deletion(ex, text, cat, ig0, 0.1, rng))
        rows.append(row)
        print(f"  {oid} {cat}: " + ", ".join(f"{k}={v:.2f}" for k, v in row.items() if isinstance(v, float)))
    return pd.DataFrame(rows)


def shap_convergence(ex: TextExplainer, tokens: pd.DataFrame) -> pd.DataFrame:
    """Acuerdo IG-SHAP según el presupuesto de SHAP, en los mismos fragmentos de token_checks.

    El explicador de SHAP para texto (particiones) con pocas evaluaciones asigna el mismo valor a grupos de
    tokens. Si el acuerdo con IG sube con max_evals, parte del desacuerdo se debe a la aproximación de SHAP.
    """
    rows = []
    for r in tokens.itertuples():
        text = ex.chunk_contributions(r.occurrence_id).sort_values(r.cat, ascending=False)["texto"].iloc[0]
        for me in SHAP_BUDGETS:
            cmp = ex.ig_vs_shap(text, r.cat, n_steps=IG_STEPS, max_evals=me)
            rows.append({"occurrence_id": r.occurrence_id, "cat": r.cat, "max_evals": me, **cmp})
            print(f"  {r.occurrence_id} max_evals={me}: rho={cmp['spearman']:.2f} unique={cmp['shap_unique']}/{cmp['n_tokens']}")
    return pd.DataFrame(rows)


def plot_deletion(curves: pd.DataFrame) -> None:
    g = curves.groupby("frac")[["top", "random"]].mean()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(g.index * 100, g["top"], marker="o", label="más contribuyentes primero")
    ax.plot(g.index * 100, g["random"], marker="o", label="al azar")
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("% de fragmentos eliminados")
    ax.set_ylabel("probabilidad media de la categoría predicha")
    ax.set_title("Fidelidad (deletion), informes de test")
    ax.legend()
    fig.tight_layout()
    fig.savefig("reports/figures/text_deletion.png", dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tokens", action="store_true")
    parser.add_argument("--anonimizado", action="store_true", help="Modelo de src.text.train_anonymized")
    parser.add_argument("--shap-convergence", action="store_true",
                        help="Solo el estudio IG-SHAP por presupuesto (usa text_sanity_tokens.csv; ~40 min)")
    args = parser.parse_args()
    set_seed()
    rng = np.random.default_rng(SEED)

    model_path = "models/text_embeddings_anon.joblib" if args.anonimizado else "models/text_embeddings.joblib"
    sfx = "_anon" if args.anonimizado else ""
    ex = TextExplainer(model_path)
    if args.shap_convergence:
        conv = shap_convergence(ex, pd.read_csv("reports/text_sanity_tokens.csv"))
        conv.to_csv("reports/text_ig_shap_convergence.csv", index=False)
        print(conv.groupby("max_evals")[["spearman", "top10_overlap", "shap_unique", "n_tokens"]].mean().round(2))
        return
    bundle = joblib.load(model_path)
    W, b = linear_params(bundle["model"])
    keep = (ex.data["occurrence_id"] != ANGROIS).values
    test_docs = list(np.flatnonzero(keep & ex.data["year"].between(*SPLITS["test"]).values))
    all_docs = list(np.flatnonzero(keep))
    X, Y = ex.doc_vecs[keep], ex.data.loc[keep, CATEGORIES].values

    print("1. Fidelidad (deletion) en test")
    curves, flips = deletion(ex, test_docs, W, b, rng)
    if not args.anonimizado:
        plot_deletion(curves)
    g = curves.groupby("frac")[["top", "random"]].mean()
    auc_top, auc_rand = np.trapezoid(g["top"], g.index), np.trapezoid(g["random"], g.index)
    flips.to_csv(f"reports/text_counterfactual_chunks{sfx}.csv", index=False)

    print("2. Randomización de etiquetas")
    lab = label_randomization(ex, X, Y, all_docs, bundle["C"], W, rng)
    print("3. Estabilidad entre folds y semillas")
    stab = stability(ex, X, Y, all_docs, bundle["C"])

    W_rand = rng.normal(size=W.shape)
    rho_head = mean_spearman(contribution_rankings(ex, all_docs, W), contribution_rankings(ex, all_docs, W_rand))

    summary = pd.DataFrame([
        {"check": "deletion_auc_top", "valor": auc_top},
        {"check": "deletion_auc_random", "valor": auc_rand},
        {"check": "flip_1_fragmento_pct", "valor": (flips["chunks_to_flip"] == 1).mean() * 100},
        {"check": "flip_frac_mediana", "valor": flips["frac_to_flip"].median()},
        {"check": "flip_nunca_pct", "valor": flips["chunks_to_flip"].isna().mean() * 100},
        {"check": "labels_random_spearman", "valor": lab["spearman_vs_original"]},
        {"check": "labels_random_f1_oof", "valor": lab["f1_oof_shuffled"]},
        {"check": "head_random_spearman", "valor": rho_head},
        {"check": "stability_spearman_mean", "valor": stab["spearman_mean"]},
        {"check": "stability_spearman_min", "valor": stab["spearman_min"]},
    ])
    summary.to_csv(f"reports/text_sanity{sfx}.csv", index=False)
    print(summary.round(3).to_string(index=False))

    if not args.skip_tokens:
        print("4-6. Checks por token (IG)")
        tokens = token_checks(ex, all_docs, rng)
        tokens.to_csv(f"reports/text_sanity_tokens{sfx}.csv", index=False)
        print(tokens.drop(columns=["occurrence_id"]).mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
