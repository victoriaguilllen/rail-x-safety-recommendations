"""Estabilidad de las explicaciones SHAP del módulo A entre periodos de entrenamiento (sección 6.4).

La estabilidad entre semillas (fra_sanity.py) es casi perfecta, pero es un control débil: la semilla solo
cambia el submuestreo. Aquí se entrena el LightGBM honesto (misma configuración, early stopping en
validación) en tres ventanas temporales disjuntas del train y se comparan sus rankings SHAP globales sobre la
misma muestra de test: si el ranking depende mucho de la época, la explicación global es frágil.

También se compara cada ventana con el modelo completo (2011-2021) y se calcula la estabilidad de la
atribución por dominio (mismos dominios que el puente texto-tabla).

Uso:
    python -m src.xai.fra_stability

Salida: reports/fra_stability_periods.csv, reports/fra_stability_rankings.csv
"""

import itertools

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.tabular.prepare_fra import load_fra
from src.tabular.train_fra import make_lgbm, split
from src.utils.seed import SEED, set_seed
from src.xai.consistency import GROUPS, feature_groups
from src.xai.fra_shap import N_SHAP, global_importance, shap_values

WINDOWS = {"2011-2014": (2011, 2014), "2015-2018": (2015, 2018), "2019-2021": (2019, 2021)}


def main() -> None:
    set_seed()
    X, y, year = load_fra(leakage=False)
    data = split(X, y, year)
    X_val, y_val = data["val"]
    X_test, _ = data["test"]
    sample = X_test.sample(min(N_SHAP, len(X_test)), random_state=SEED)

    importances = {"2011-2021 (completo)": global_importance(
        shap_values(joblib.load("models/fra_lightgbm_honesto.joblib"), sample), X.columns)}
    for name, (a, b) in WINDOWS.items():
        m = year.between(a, b)
        model = make_lgbm().fit(X[m], y[m], eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(100, verbose=False)])
        importances[name] = global_importance(shap_values(model, sample), X.columns)
        print(f"{name}: {int(m.sum())} accidentes, {model.best_iteration_} árboles, top-5 {list(importances[name].index[:5])}")

    imp = pd.DataFrame(importances)
    imp.to_csv("reports/fra_stability_rankings.csv")
    groups = feature_groups(imp.index)
    dom = imp.groupby(groups).sum().reindex(GROUPS)
    dom = dom / dom.sum()

    rows = []
    for a, b in itertools.combinations(imp.columns, 2):
        top_a, top_b = set(imp[a].nlargest(10).index), set(imp[b].nlargest(10).index)
        rows.append({"par": f"{a} vs {b}", "spearman_variables": spearmanr(imp[a], imp[b])[0],
                     "top10_comun": len(top_a & top_b), "spearman_dominios": spearmanr(dom[a], dom[b])[0]})
    out = pd.DataFrame(rows)
    out.to_csv("reports/fra_stability_periods.csv", index=False)
    print(out.round(3).to_string(index=False))
    print("\nReparto de |SHAP| por dominio en cada modelo:")
    print(dom.round(3).to_string())
    print("\nTop-10 por ventana:")
    print(pd.DataFrame({c: imp[c].nlargest(10).index.values for c in imp.columns}).to_string())


if __name__ == "__main__":
    main()
