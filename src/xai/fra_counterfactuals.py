"""Contrafactuales del módulo A con DiCE (sección 6.2).

Pregunta: para un accidente que el modelo honesto clasifica como fallo de vía (T), ¿qué condiciones
previas tendrían que cambiar para que dejara de predecir T?

El modelo multiclase se envuelve como binario P(T) frente a resto, porque DiCE pide una clase objetivo
concreta. Solo se dejan variar condiciones operativas (velocidad, clase y tipo de vía, señalización,
método de operación, tipo de equipo, hora, toneladas); no se tocan el estado, el ferrocarril ni el año.

Uso:
    python -m src.xai.fra_counterfactuals

Salida: reports/fra_counterfactuals.csv
"""

import dice_ml
import joblib
import numpy as np
import pandas as pd

from src.tabular.prepare_fra import load_fra
from src.tabular.train_fra import split
from src.utils.seed import SEED, set_seed

FEATURES_TO_VARY = ["Train Speed", "Track Class", "Track Type", "Signalization", "Method of Operation",
                    "Equipment Type", "Hour", "Gross Tonnage"]
N_CASES = 3
N_CF = 3


class TrackVsRest:
    """Adaptador sklearn: P(no T), P(T), restaurando los tipos categóricos que espera LightGBM."""

    def __init__(self, model, template: pd.DataFrame):
        self.model = model
        self.categories = {c: template[c].cat.categories for c in template.select_dtypes("category")}
        self.columns = template.columns
        self.t = list(model.classes_).index("T")

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.columns].copy()
        for c, cats in self.categories.items():
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        for c in self.columns.difference(list(self.categories)):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        return X

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(self._prepare(X))[:, self.t]
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def main() -> None:
    set_seed()
    X, y, year = load_fra(leakage=False)
    data = split(X, y, year)
    (X_tr, y_tr), (X_te, y_te) = data["train"], data["test"]
    model = joblib.load("models/fra_lightgbm_honesto.joblib")
    wrapper = TrackVsRest(model, X_tr)

    categorical = list(wrapper.categories)
    # DiCE trabaja con texto en las categóricas y sin nulos en las numéricas usadas
    def to_dice(df):
        df = df.copy()
        for c in categorical:
            df[c] = df[c].astype(str)
        return df.fillna(df.median(numeric_only=True))

    train_df = to_dice(X_tr).assign(is_T=(y_tr == "T").astype(int).values)
    d = dice_ml.Data(dataframe=train_df, continuous_features=[c for c in X_tr.columns if c not in categorical],
                     outcome_name="is_T")
    m = dice_ml.Model(model=wrapper, backend="sklearn")
    explainer = dice_ml.Dice(d, m, method="random")

    # Casos: accidentes de test que son T y el modelo predice T con alta probabilidad
    test = to_dice(X_te)
    p_t = wrapper.predict_proba(test)[:, 1]
    # DiCE exige que las categorías del caso existan en train (p. ej. ferrocarriles nuevos en 2024)
    seen = np.all([test[c].isin(set(train_df[c])) for c in categorical], axis=0)
    candidates = test[(y_te.values == "T") & (p_t > 0.7) & seen]
    cases = candidates.sample(N_CASES, random_state=SEED)

    rows = []
    for idx, case in cases.iterrows():
        cf = explainer.generate_counterfactuals(case.to_frame().T, total_CFs=N_CF, desired_class=0,
                                                features_to_vary=FEATURES_TO_VARY, random_seed=SEED)
        found = cf.cf_examples_list[0].final_cfs_df
        if found is None or found.empty:
            rows.append({"case": idx, "cf": None, "cambios": "sin contrafactual"})
            continue
        for j, (_, alt) in enumerate(found.iterrows()):
            changes = {c: (case[c], alt[c]) for c in FEATURES_TO_VARY if str(case[c]) != str(alt[c])}
            rows.append({"case": idx, "p_T_original": round(float(wrapper.predict_proba(case.to_frame().T)[0, 1]), 2),
                         "cf": j, "p_T_cf": round(float(wrapper.predict_proba(alt.drop("is_T").to_frame().T)[0, 1]), 2),
                         "cambios": "; ".join(f"{c}: {a} -> {b}" for c, (a, b) in changes.items())})
    out = pd.DataFrame(rows)
    out.to_csv("reports/fra_counterfactuals.csv", index=False)
    pd.set_option("display.max_colwidth", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
