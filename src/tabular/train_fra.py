"""Módulo A: predicción de la familia de causa (T/H/S/E/M) con datos FRA.

Entrena baseline (regresión logística) y modelo principal (LightGBM) con dos conjuntos de variables:
- honesto:  solo condiciones conocidas antes del accidente;
- con fuga: además, variables que solo se conocen después (experimento "antes" de la sección 7.1).

Split temporal: train 2011-2021, validación 2022-2023, test 2024-2026.
Desbalanceo: class_weight="balanced" en ambos modelos (la familia S es ~2 %).

Uso:
    python -m src.tabular.train_fra

Salidas:
    reports/fra_metrics.csv
    reports/figures/fra_confusion_<modelo>_<conjunto>.png
    models/fra_<modelo>_<conjunto>.joblib
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.tabular.prepare_fra import load_fra
from src.utils.seed import SEED, set_seed

CLASSES = ["E", "H", "M", "S", "T"]
SPLITS = {"train": (2011, 2021), "val": (2022, 2023), "test": (2024, 2026)}
FIG_DIR = Path("reports/figures")
MODEL_DIR = Path("models")


def split(X, y, year):
    return {name: (X[year.between(a, b)], y[year.between(a, b)]) for name, (a, b) in SPLITS.items()}


def make_logreg(X: pd.DataFrame):
    categorical = X.select_dtypes("category").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), categorical),
    ])
    return make_pipeline(pre, LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def make_lgbm():
    # Regularización elegida en validación: con 31 hojas y 30 muestras mínimas el F1 de validación era
    # el mismo (0,44) pero train llegaba a 0,90; con esta configuración train baja a ~0,78
    return lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                              cat_smooth=50, min_data_per_group=200,
                              class_weight="balanced", random_state=SEED, verbose=-1)


def evaluate(model, data) -> list[dict]:
    rows = []
    for name, (X, y) in data.items():
        proba = model.predict_proba(X)
        pred = np.array(model.classes_)[proba.argmax(1)]
        rows.append({"split": name, "n": len(y), "f1_macro": f1_score(y, pred, average="macro"),
                     "roc_auc_ovr": roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=model.classes_)})
    return rows


def save_confusion(model, X, y, tag: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_estimator(model, X, y, labels=CLASSES, normalize="true",
                                          values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(f"Test (2024-2026): {tag}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fra_confusion_{tag}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    results = []
    for feature_set, leakage in [("honesto", False), ("con_fuga", True)]:
        X, y, year = load_fra(leakage=leakage)
        data = split(X, y, year)
        X_tr, y_tr = data["train"]
        X_val, y_val = data["val"]

        logreg = make_logreg(X).fit(X_tr, y_tr)
        lgbm = make_lgbm().fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                               callbacks=[lgb.early_stopping(100, verbose=False)])

        for model_name, model in [("logreg", logreg), ("lightgbm", lgbm)]:
            tag = f"{model_name}_{feature_set}"
            for row in evaluate(model, data):
                results.append({"modelo": model_name, "variables": feature_set, "n_features": X.shape[1], **row})
            save_confusion(model, *data["test"], tag)
            joblib.dump(model, MODEL_DIR / f"fra_{tag}.joblib")
        print(f"{feature_set}: LightGBM paró en {lgbm.best_iteration_} árboles")

    metrics = pd.DataFrame(results)
    metrics.to_csv("reports/fra_metrics.csv", index=False)
    print(metrics.pivot_table(index=["variables", "modelo"], columns="split",
                              values=["f1_macro", "roc_auc_ovr"]).round(3).to_string())


if __name__ == "__main__":
    main()
