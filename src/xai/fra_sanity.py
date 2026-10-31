"""Sanity checks de las explicaciones del módulo A (sección 6.4).

1. Randomización de etiquetas: se entrena el mismo LightGBM con las familias barajadas en train.
   Esperado: F1 en test ~ azar y ranking SHAP sin relación con el del modelo real.
2. Estabilidad entre semillas: 3 modelos con semillas distintas (afectan al submuestreo de filas y
   columnas). Esperado: rankings SHAP muy correlacionados.
3. Fidelidad (deletion): se "eliminan" las variables más importantes según SHAP (se sustituyen por
   un valor neutro: la mediana o la categoría más frecuente de train) y se mide la caída de F1,
   frente a eliminar variables al azar.

Uso:
    python -m src.xai.fra_sanity

Salidas: reports/fra_sanity.csv, reports/figures/fra_deletion.png
"""

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from src.tabular.prepare_fra import load_fra
from src.tabular.train_fra import make_lgbm, split
from src.utils.seed import SEED, set_seed
from src.xai.fra_shap import global_importance, shap_values

N_SHAP = 2000


def fit(X_tr, y_tr, X_val, y_val, seed):
    model = make_lgbm().set_params(random_state=seed)
    return model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(100, verbose=False)])


def neutralize(X: pd.DataFrame, cols, reference: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in cols:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = pd.Categorical([reference[c].mode()[0]] * len(X), categories=X[c].cat.categories)
        else:
            X[c] = reference[c].median()
    return X


def main() -> None:
    set_seed()
    rng = np.random.default_rng(SEED)
    X, y, year = load_fra(leakage=False)
    data = split(X, y, year)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = data["train"], data["val"], data["test"]
    sample = X_te.sample(N_SHAP, random_state=SEED)
    rows = []

    real = fit(X_tr, y_tr, X_val, y_val, SEED)
    imp_real = global_importance(shap_values(real, sample), sample.columns)
    f1_real = f1_score(y_te, real.predict(X_te), average="macro")

    # 1. Etiquetas barajadas (también en validación, para que el early stopping no use etiquetas reales)
    shuffled = fit(X_tr, pd.Series(rng.permutation(y_tr.values), index=y_tr.index),
                   X_val, pd.Series(rng.permutation(y_val.values), index=y_val.index), SEED)
    imp_shuf = global_importance(shap_values(shuffled, sample), sample.columns)
    rho = spearmanr(imp_real, imp_shuf.reindex(imp_real.index))[0]
    rows += [{"check": "etiquetas reales", "f1_test": f1_real},
             {"check": "etiquetas barajadas", "f1_test": f1_score(y_te, shuffled.predict(X_te), average="macro"),
              "spearman_vs_real": rho, "media_abs_shap_ratio": imp_shuf.sum() / imp_real.sum()}]

    # 2. Estabilidad entre semillas
    importances = [imp_real] + [global_importance(shap_values(fit(X_tr, y_tr, X_val, y_val, s), sample),
                                                  sample.columns) for s in (1, 2)]
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        a, b = importances[i], importances[j].reindex(importances[i].index)
        rows.append({"check": f"estabilidad semillas {i}-{j}", "spearman_vs_real": spearmanr(a, b)[0],
                     "top10_overlap": len(set(a.head(10).index) & set(b.head(10).index))})

    # 3. Deletion: neutralizar las k más importantes frente a k al azar
    ks = [0, 1, 2, 3, 5, 8, 12, 20]
    order = imp_real.index.tolist()
    curve_shap, curve_rand = [], []
    for k in ks:
        curve_shap.append(f1_score(y_te, real.predict(neutralize(X_te, order[:k], X_tr)), average="macro"))
        rand = [f1_score(y_te, real.predict(neutralize(X_te, rng.choice(order, k, replace=False), X_tr)),
                         average="macro") for _ in range(3)]
        curve_rand.append(np.mean(rand))
    rows += [{"check": f"deletion k={k}", "f1_shap_order": a, "f1_random_order": b}
             for k, a, b in zip(ks, curve_shap, curve_rand)]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, curve_shap, "o-", label="eliminando por orden SHAP")
    ax.plot(ks, curve_rand, "s--", label="eliminando al azar (media de 3)")
    ax.axhline(0.2, color="grey", lw=0.8, ls=":", label="azar (5 clases)")
    ax.set_xlabel("nº de variables neutralizadas"); ax.set_ylabel("F1 macro (test)")
    ax.set_title("Fidelidad de SHAP (deletion), módulo FRA"); ax.legend()
    fig.tight_layout(); fig.savefig("reports/figures/fra_deletion.png", dpi=150); plt.close(fig)

    out = pd.DataFrame(rows)
    out.to_csv("reports/fra_sanity.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
