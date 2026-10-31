"""Intentos de mejora del modelo honesto de FRA con variables nuevas sugeridas por la XAI (sección 7.1).

Los dependence plots de SHAP muestran que la velocidad interactúa con la clase de vía (fra_shap_dependence_*).
Se añaden variables de dominio, todas conocidas antes del accidente:
- exceso sobre el límite de velocidad de la clase de vía (49 CFR 213.9, límites de mercancías:
  X/1 = 10 mph, 2 = 25, 3 = 40, 4 = 60, 5 = 80, 6 = 110, 7 = 125, 8 = 160);
- exceso sobre la velocidad máxima autorizada y velocidad relativa (tren / máxima);
- horas totales de servicio de maquinista y conductor (fatiga);
- total de vagones y toneladas por vagón;
- nocturnidad (0-5 h).

Variantes (misma configuración de LightGBM y early stopping en validación):
A. honesto actual (50 variables)
B. A + variables nuevas
C. sin estado/ferrocarril/calendario + variables nuevas
D. la mejor de B/C con una rejilla pequeña de num_leaves y min_child_samples elegida en validación
Regla fijada antes de mirar el test: gana la de mejor F1 macro en validación (2022-2023, 4.314 accidentes).

Uso:
    python -m src.tabular.improve_fra

Salidas: reports/fra_improve.csv, reports/fra_improve_new_features_shap.csv
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.tabular.prepare_fra import load_fra
from src.tabular.remove_context import CALENDAR, GEO_ORG
from src.tabular.train_fra import evaluate, make_lgbm, split
from src.utils.seed import SEED, set_seed
from src.xai.consistency import DOMAINS, FEATURE_DOMAIN, GROUPS, N_SAMPLE, group_sum
from src.xai.fra_shap import global_importance, shap_values

CLASS_LIMIT_MPH = {"X": 10, "1": 10, "2": 25, "3": 40, "4": 60, "5": 80, "6": 110, "7": 125, "8": 160, "9": 200}
NEW_DOMAIN = {"Exceso sobre límite de clase": "H", "Exceso sobre velocidad máxima": "H", "Velocidad relativa": "H",
              "Horas servicio maquinista": "H", "Horas servicio conductor": "H", "Total vagones": "E",
              "Toneladas por vagón": "E", "Nocturno": "contexto"}
GRID = [(15, 100), (31, 100), (15, 50), (31, 200), (63, 200)]
N_BOOT = 1000


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    limit = X["Track Class"].astype(str).map(CLASS_LIMIT_MPH)
    X["Exceso sobre límite de clase"] = X["Train Speed"] - limit
    X["Exceso sobre velocidad máxima"] = X["Train Speed"] - X["Maximum Speed"]
    X["Velocidad relativa"] = X["Train Speed"] / X["Maximum Speed"].where(X["Maximum Speed"] > 0)
    X["Horas servicio maquinista"] = X["Hours Engineers On Duty"] + X["Minutes Engineers On Duty"].fillna(0) / 60
    X["Horas servicio conductor"] = X["Hours Conductors On Duty"] + X["Minutes Conductors On Duty"].fillna(0) / 60
    cars = X[["Loaded Freight Cars", "Empty Freight Cars", "Loaded Passenger Cars", "Empty Passenger Cars"]].sum(axis=1)
    X["Total vagones"] = cars
    X["Toneladas por vagón"] = X["Gross Tonnage"] / cars.where(cars > 0)
    X["Nocturno"] = X["Hour"].between(0, 5).astype(float).where(X["Hour"].notna())
    return X


def fit(data, num_leaves=15, min_child=100):
    m = make_lgbm().set_params(num_leaves=num_leaves, min_child_samples=min_child)
    return m.fit(*data["train"], eval_set=[data["val"]], callbacks=[lgb.early_stopping(100, verbose=False)])


def domain_alignment(model, X_sample, y_sample) -> tuple[float, float]:
    sv = shap_values(model, X_sample)
    k = np.array([list(model.classes_).index(c) for c in y_sample])
    sv_true = sv[np.arange(len(y_sample)), :, k]
    lookup = {f: d for d, feats in FEATURE_DOMAIN.items() for f in feats} | NEW_DOMAIN
    groups = np.array([lookup.get(c, "contexto") for c in X_sample.columns])
    g, g_abs = group_sum(sv_true, groups, GROUPS), group_sum(np.abs(sv_true), groups, GROUPS)
    top = np.array(DOMAINS)[g[:, :len(DOMAINS)].argmax(1)]
    return (top == y_sample).mean() * 100, (g_abs[:, -1] / g_abs.sum(1)).mean() * 100


def main() -> None:
    set_seed()
    X, y, year = load_fra(leakage=False)
    Xn = add_features(X)
    no_ctx = [c for c in Xn.columns if c not in GEO_ORG + CALENDAR]
    variants = {"A. honesto actual": X.columns.tolist(), "B. + variables nuevas": Xn.columns.tolist(),
                "C. sin contexto + variables nuevas": no_ctx}

    rng = np.random.default_rng(SEED)
    test_pos = np.flatnonzero(year.between(2024, 2026).values)
    sample_pos = np.sort(rng.choice(test_pos, min(N_SAMPLE, len(test_pos)), replace=False))
    _, y_test = split(Xn, y, year)["test"]
    boot = [np.random.default_rng(SEED + i).integers(0, len(y_test), len(y_test)) for i in range(N_BOOT)]

    rows, models, preds = [], {}, {}
    for name, cols in variants.items():
        data = split(Xn[cols], y, year)
        m = fit(data)
        models[name], preds[name] = (m, cols), np.array(m.classes_)[m.predict_proba(data["test"][0]).argmax(1)]
        perf = {r["split"]: r for r in evaluate(m, data)}
        rows.append({"variante": name, "n_variables": len(cols), "num_leaves": 15, "min_child": 100,
                     **{f"f1_{s}": perf[s]["f1_macro"] for s in ("train", "val", "test")}, "auc_test": perf["test"]["roc_auc_ovr"]})
        print(f"{name}: F1 val {perf['val']['f1_macro']:.3f}")

    best_bc = max(rows[1:], key=lambda r: r["f1_val"])["variante"]
    cols = variants[best_bc]
    data = split(Xn[cols], y, year)
    grid_scores = {}
    for nl, mc in GRID:
        m = fit(data, nl, mc)
        grid_scores[(nl, mc)] = (f1_score(data["val"][1], m.predict(data["val"][0]), average="macro"), m)
    (nl, mc), (_, m) = max(grid_scores.items(), key=lambda kv: kv[1][0])
    print("Rejilla (F1 val):", {k: round(v[0], 3) for k, v in grid_scores.items()})
    name = f"D. {best_bc[3:]} + rejilla"
    models[name], preds[name] = (m, cols), np.array(m.classes_)[m.predict_proba(data["test"][0]).argmax(1)]
    perf = {r["split"]: r for r in evaluate(m, data)}
    rows.append({"variante": name, "n_variables": len(cols), "num_leaves": nl, "min_child": mc,
                 **{f"f1_{s}": perf[s]["f1_macro"] for s in ("train", "val", "test")}, "auc_test": perf["test"]["roc_auc_ovr"]})

    out = pd.DataFrame(rows)
    yt, base = y_test.values, preds["A. honesto actual"]
    for i, r in out.iterrows():
        d = np.array([f1_score(yt[b], preds[r["variante"]][b], average="macro") - f1_score(yt[b], base[b], average="macro") for b in boot])
        out.loc[i, "dif_test_ic95"] = f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
        mdl, c = models[r["variante"]]
        out.loc[i, "alineacion_dominio_pct"], out.loc[i, "peso_contexto_pct"] = domain_alignment(
            mdl, Xn.iloc[sample_pos][c], y.iloc[sample_pos].values)
    out["elegida"] = out["f1_val"] == out["f1_val"].max()
    out.to_csv("reports/fra_improve.csv", index=False)
    print(out.round(3).to_string(index=False))

    m, c = models[out.loc[out["elegida"], "variante"].iloc[0]]
    imp = global_importance(shap_values(m, Xn.iloc[sample_pos][c]), c)
    imp = imp.reset_index().rename(columns={"index": "variable", 0: "shap"})
    imp["rank"] = np.arange(1, len(imp) + 1)
    imp["nueva"] = imp["variable"].isin(list(NEW_DOMAIN))
    imp.to_csv("reports/fra_improve_new_features_shap.csv", index=False)
    print("\nVariables nuevas en el ranking SHAP del modelo elegido:")
    print(imp[imp["nueva"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
