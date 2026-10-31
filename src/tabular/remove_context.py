"""Mejora del modelo guiada por la XAI en el módulo A (sección 7.1): quitar variables de contexto.

SHAP del modelo honesto pone State Code y Reporting Railroad Code en el top-4, y el puente texto-tabla
(src/xai/consistency.py) muestra que en los desacuerdos el tabular se apoya en variables de contexto
(estado, ferrocarril) e indicadores del tipo de operación. Aquí se reentrena el LightGBM honesto (misma
configuración y early stopping en validación) sin esas variables y se compara:
- rendimiento en validación y test, con IC95 bootstrap pareado de la diferencia en test;
- alineación de la explicación con la causa: % de accidentes cuyo dominio con más SHAP es su familia real
  (mismo método y muestra que el puente);
- peso del contexto restante en la atribución.

Uso:
    python -m src.tabular.remove_context

Salidas: reports/fra_context_before_after.csv, reports/fra_context_top_features.csv
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.tabular.prepare_fra import load_fra
from src.tabular.train_fra import CLASSES, evaluate, make_lgbm, split
from src.utils.seed import SEED, set_seed
from src.xai.consistency import DOMAINS, GROUPS, N_SAMPLE, feature_groups, group_sum
from src.xai.fra_shap import global_importance, shap_values

GEO_ORG = ["State Code", "District", "Reporting Railroad Code", "Reporting Railroad Class",
           "Reporting Railroad Passenger", "Reporting Railroad Commuter", "Reporting Railroad Switching Terminal",
           "Reporting Railroad Tourist", "Reporting Railroad Freight", "Reporting Railroad Short Line"]
CALENDAR = ["Accident Year", "Accident Month", "Day"]
VARIANTS = {"honesto (todas)": [], "sin estado/ferrocarril": GEO_ORG, "sin estado/ferrocarril/calendario": GEO_ORG + CALENDAR}
N_BOOT = 1000


def main() -> None:
    set_seed()
    X, y, year = load_fra(leakage=False)
    data_full = split(X, y, year)
    X_test, y_test = data_full["test"]
    rng = np.random.default_rng(SEED)
    # misma muestra que el puente: índices posicionales de test elegidos con la misma semilla
    test_pos = np.flatnonzero(year.between(2024, 2026).values)
    sample_pos = np.sort(rng.choice(test_pos, min(N_SAMPLE, len(test_pos)), replace=False))
    boot = [np.random.default_rng(SEED + i).integers(0, len(y_test), len(y_test)) for i in range(N_BOOT)]

    rows, preds, tops = [], {}, []
    for name, drop in VARIANTS.items():
        cols = [c for c in X.columns if c not in drop]
        data = {k: (Xs[cols], ys) for k, (Xs, ys) in data_full.items()}
        model = make_lgbm().fit(*data["train"], eval_set=[data["val"]], callbacks=[lgb.early_stopping(100, verbose=False)])
        perf = {r["split"]: r for r in evaluate(model, data)}
        preds[name] = np.array(model.classes_)[model.predict_proba(X_test[cols]).argmax(1)]

        Xs = X.iloc[sample_pos][cols]
        ys = y.iloc[sample_pos].values
        sv = shap_values(model, Xs)
        k = np.array([list(model.classes_).index(c) for c in ys])
        sv_true = sv[np.arange(len(ys)), :, k]
        fg = feature_groups(cols)
        g, g_abs = group_sum(sv_true, fg, GROUPS), group_sum(np.abs(sv_true), fg, GROUPS)
        top_dom = np.array(DOMAINS)[g[:, :len(DOMAINS)].argmax(1)]
        imp = global_importance(sv, cols)
        tops += [{"variante": name, "rank": r, "variable": v, "shap": s} for r, (v, s) in enumerate(imp.head(10).items(), 1)]

        rows.append({"variante": name, "n_variables": len(cols), "arboles": model.best_iteration_,
                     "f1_train": perf["train"]["f1_macro"], "f1_val": perf["val"]["f1_macro"],
                     "f1_test": perf["test"]["f1_macro"], "auc_test": perf["test"]["roc_auc_ovr"],
                     "alineacion_dominio_pct": (top_dom == ys).mean() * 100,
                     "peso_contexto_pct": (g_abs[:, -1] / g_abs.sum(1)).mean() * 100})
        print(f"{name}: {len(cols)} variables, F1 test {perf['test']['f1_macro']:.3f}, top-5 SHAP: {list(imp.index[:5])}")

    out = pd.DataFrame(rows)
    yt = y_test.values
    base = preds["honesto (todas)"]
    for i, name in enumerate(VARIANTS):
        if i == 0:
            continue
        d = np.array([f1_score(yt[b], preds[name][b], average="macro") - f1_score(yt[b], base[b], average="macro") for b in boot])
        out.loc[i, "dif_f1_test_ic95"] = f"[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]"
    out.to_csv("reports/fra_context_before_after.csv", index=False)
    pd.DataFrame(tops).to_csv("reports/fra_context_top_features.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
