"""XAI del módulo A (FRA): TreeSHAP, permutation importance y detección de fuga.

1. Modelo con fuga: ranking SHAP global. Si las variables de POST_ACCIDENT ocupan los primeros puestos,
   SHAP ha detectado la fuga (sección 7.1).
2. Modelo honesto: importancia SHAP global (media de |SHAP| sobre todas las clases), beeswarm por familia
   y dependence plot velocidad × clase de vía.
3. Acuerdo entre métodos: SHAP frente a permutation importance (correlación de Spearman y solapamiento top-10).

Uso:
    python -m src.xai.fra_shap

Salidas en reports/figures/ (fra_shap_*.png) y reports/fra_importances.csv
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from src.tabular import feature_sets as fs
from src.tabular.prepare_fra import load_fra
from src.tabular.train_fra import split
from src.utils.seed import SEED, set_seed

FIG = Path("reports/figures")
N_SHAP = 3000  # muestra de test para SHAP (el cálculo exacto en todo el test es innecesariamente lento)


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """Array (n, features, clases) de valores SHAP."""
    values = shap.TreeExplainer(model).shap_values(X)
    values = np.asarray(values)
    if values.shape[0] == len(model.classes_) and values.shape[1] == len(X):  # formato antiguo: lista por clase
        values = values.transpose(1, 2, 0)
    return values


def global_importance(values: np.ndarray, columns) -> pd.Series:
    return pd.Series(np.abs(values).mean(axis=(0, 2)), index=columns).sort_values(ascending=False)


def plot_bar(importance: pd.Series, title: str, path: Path, highlight: set[str] = frozenset()) -> None:
    top = importance.head(15)[::-1]
    colors = ["#c0392b" if c in highlight else "#2c6fbb" for c in top.index]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index, top.values, color=colors)
    ax.set_xlabel("media |SHAP| (todas las familias)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed()
    rows = []

    # 1. Modelo con fuga
    X, y, year = load_fra(leakage=True)
    X_test, y_test = split(X, y, year)["test"]
    sample = X_test.sample(min(N_SHAP, len(X_test)), random_state=SEED)
    leaky = joblib.load("models/fra_lightgbm_con_fuga.joblib")
    imp_leaky = global_importance(shap_values(leaky, sample), sample.columns)
    post = set(fs.POST_ACCIDENT) | {f"has {c}" for c in fs.POST_ACCIDENT}
    plot_bar(imp_leaky, "Modelo con fuga\n(rojo = variable posterior al accidente)",
             FIG / "fra_shap_fuga.png", highlight=post)
    top10 = imp_leaky.head(10).index
    print(f"Modelo con fuga: {sum(c in post for c in top10)}/10 del top-10 SHAP son variables posteriores")
    print(imp_leaky.head(10).round(3).to_string())

    # 2. Modelo honesto
    X, y, year = load_fra(leakage=False)
    data = split(X, y, year)
    X_test, y_test = data["test"]
    sample = X_test.sample(min(N_SHAP, len(X_test)), random_state=SEED)
    model = joblib.load("models/fra_lightgbm_honesto.joblib")
    values = shap_values(model, sample)
    imp_shap = global_importance(values, sample.columns)
    plot_bar(imp_shap, "Modelo honesto: importancia SHAP global", FIG / "fra_shap_honesto.png")

    for k, family in enumerate(model.classes_):
        shap.summary_plot(values[:, :, k], sample, max_display=12, show=False)
        plt.title(f"Familia {family}: {fs.CAUSE_FAMILIES[family]}")
        plt.tight_layout()
        plt.savefig(FIG / f"fra_shap_beeswarm_{family}.png", dpi=150)
        plt.close()

    # Interacción velocidad × clase de vía para la familia T (vía)
    t = list(model.classes_).index("T")
    numeric_sample = sample.copy()
    numeric_sample["Track Class"] = numeric_sample["Track Class"].cat.codes
    shap.dependence_plot("Train Speed", values[:, :, t], numeric_sample, interaction_index="Track Class", show=False)
    plt.title("Familia T: velocidad del tren, coloreado por clase de vía")
    plt.tight_layout()
    plt.savefig(FIG / "fra_shap_dependence_speed_trackclass.png", dpi=150)
    plt.close()

    # 3. Permutation importance (caída de F1 macro al barajar cada variable), sobre la misma muestra
    perm = permutation_importance(model, sample, y_test.loc[sample.index], scoring="f1_macro",
                                  n_repeats=5, random_state=SEED, n_jobs=1)  # n_jobs>1 + OpenMP de LightGBM da segfault en macOS
    imp_perm = pd.Series(perm.importances_mean, index=sample.columns).sort_values(ascending=False)
    rho, _ = spearmanr(imp_shap, imp_perm.reindex(imp_shap.index))
    overlap = len(set(imp_shap.head(10).index) & set(imp_perm.head(10).index))
    print(f"\nSHAP vs permutation: Spearman = {rho:.2f}, solapamiento top-10 = {overlap}/10")

    pd.DataFrame({"shap_honesto": imp_shap, "permutation_honesto": imp_perm}).to_csv("reports/fra_importances.csv")
    imp_leaky.rename("shap_con_fuga").to_csv("reports/fra_importances_fuga.csv")
    print("\nTop-10 honesto (SHAP):"); print(imp_shap.head(10).round(3).to_string())
    print("\nTop-10 honesto (permutation):"); print(imp_perm.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
