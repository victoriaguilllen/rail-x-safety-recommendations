"""Casos FRA para el waterfall de SHAP de la web (site/data/fra_cases.json).

Proceso aparte de src.web.export_site: LightGBM y PyTorch en el mismo proceso dan un segfault en macOS
(cada uno carga su libomp).

Uso:
    python -m src.web.export_fra
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.tabular.prepare_fra import load_fra, load_raw
from src.tabular.train_fra import split
from src.xai.fra_shap import shap_values

OUT = Path("site/data/fra_cases.json")
FRA_FAMILIES = {"T": "Vía / infraestructura", "H": "Factor humano", "S": "Señalización", "E": "Material rodante",
                "M": "Otros / externos"}


def r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def fra_cases(n_features: int = 10) -> list[dict]:
    """Accidentes FRA de test (2024-2026) para el waterfall de SHAP: por familia, el acierto más seguro, y los
    dos errores más seguros. Modelo honesto (sin variables posteriores al accidente)."""
    X, y, year = load_fra(leakage=False)
    Xt, yt = split(X, y, year)["test"]
    model = joblib.load("models/fra_lightgbm_honesto.joblib")
    classes = list(model.classes_)
    P = model.predict_proba(Xt)
    pred = np.array(classes)[P.argmax(1)]
    conf = P.max(1)
    picks = []
    for c in classes:
        ok = np.flatnonzero((yt.values == c) & (pred == c))
        if len(ok):
            picks.append(ok[conf[ok].argmax()])
    wrong = np.flatnonzero(pred != yt.values)
    picks += list(wrong[np.argsort(-conf[wrong])[:2]])
    rows = Xt.iloc[picks]
    explainer = shap.TreeExplainer(model)
    sv = shap_values(model, rows)
    base = np.atleast_1d(explainer.expected_value)
    raw = load_raw().loc[rows.index]
    out = []
    for j, (idx, row) in enumerate(rows.iterrows()):
        k = classes.index(pred[picks[j]])
        vals = sv[j, :, k]
        order = np.argsort(-np.abs(vals))
        top = order[:n_features]
        feats = [{"name": X.columns[i], "value": None if pd.isna(row.iloc[i]) else (r(row.iloc[i], 3) if isinstance(row.iloc[i], (int, float, np.number)) else str(row.iloc[i])),
                  "shap": r(vals[i], 4)} for i in top]
        out.append({"date": str(raw.loc[idx, "Date"].date()), "true": yt.loc[idx], "pred": pred[picks[j]],
                    "proba": {c: r(P[picks[j], i], 3) for i, c in enumerate(classes)},
                    "base": r(base[k], 4), "rest": r(vals[order[n_features:]].sum(), 4), "features": feats,
                    "cause": str(raw.loc[idx, "Accident Cause"]), "narrative": str(raw.loc[idx, "Narrative"])[:1200]})
    return out


def main() -> None:
    cases = fra_cases()
    OUT.write_text(json.dumps({"families": FRA_FAMILIES, "cases": cases}, ensure_ascii=False))
    for c in cases:
        print(c["date"], "real", c["true"], "predicha", c["pred"], c["features"][0]["name"])


if __name__ == "__main__":
    main()
