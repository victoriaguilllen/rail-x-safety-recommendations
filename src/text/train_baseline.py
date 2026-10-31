"""Módulo B, baseline: TF-IDF + regresión logística one-vs-rest (multietiqueta C1-C7).

Evaluación:
- Split temporal: train 2006-2012, validación 2013-2015, test 2016+ (simula aprender del pasado).
  El hiperparámetro C se elige por CV (3 folds) sobre train+validación: el split de validación es pequeño.
- Validación cruzada estratificada multietiqueta (5 folds, iterative stratification) sobre todo el corpus,
  porque el test temporal es pequeño y la mezcla de etiquetas cambia mucho con la época.
Angrois (ES-2566) se excluye siempre: es el caso de estudio.

Métricas: F1 macro, F1 micro, Hamming loss, ROC-AUC por etiqueta (si la etiqueta tiene ambas clases).

Uso:
    python -m src.text.train_baseline

Salidas:
    reports/text_baseline_metrics.csv, reports/text_baseline_auc_per_label.csv
    models/text_baseline.joblib  (entrenado en train+val, para la XAI)
"""

import joblib
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from src.labeling.agreement import CATEGORIES
from src.utils.seed import SEED, set_seed

DATA = "data/processed/text_dataset.parquet"
ANGROIS = "ES-2566"
SPLITS = {"train": (2006, 2012), "val": (2013, 2015), "test": (2016, 2100)}
C_GRID = [0.03, 0.1, 0.3, 1, 3, 10, 30]


def make_model(C: float):
    tfidf = TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=2, max_df=0.9,
                            sublinear_tf=True, max_features=50000)
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    return make_pipeline(tfidf, OneVsRestClassifier(lr))


def metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> tuple[dict, dict]:
    pred = (proba >= threshold).astype(int)
    summary = {"f1_macro": f1_score(y_true, pred, average="macro", zero_division=0),
               "f1_micro": f1_score(y_true, pred, average="micro", zero_division=0),
               "hamming": hamming_loss(y_true, pred)}
    auc = {c: roc_auc_score(y_true[:, k], proba[:, k]) if 0 < y_true[:, k].sum() < len(y_true) else np.nan
           for k, c in enumerate(CATEGORIES)}
    summary["roc_auc_macro"] = np.nanmean(list(auc.values()))
    return summary, auc


def select_C(X, Y: np.ndarray, factory, grid) -> float:
    """C con mejor F1 macro en CV estratificada multietiqueta (3 folds) sobre train+validación.

    El split de validación temporal tiene pocas decenas de informes: elegir C solo con él es muy ruidoso.
    El test temporal no se usa aquí.
    """
    cv = MultilabelStratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    take = (lambda A, i: A.iloc[i]) if hasattr(X, "iloc") else (lambda A, i: A[i])
    scores = {}
    for C in grid:
        oof = np.zeros(Y.shape)
        for i_tr, i_te in cv.split(np.zeros(len(Y)), Y):
            oof[i_te] = factory(C).fit(take(X, i_tr), Y[i_tr]).predict_proba(take(X, i_te))
        scores[C] = metrics(Y, oof)[0]["f1_macro"]
    best = max(scores, key=scores.get)
    print(f"F1 macro (CV en train+val) por C: { {k: round(v, 3) for k, v in scores.items()} } -> C = {best}")
    return best


def load() -> pd.DataFrame:
    data = pd.read_parquet(DATA)
    return data[data["occurrence_id"] != ANGROIS].reset_index(drop=True)


def temporal_split(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {name: data[data["year"].between(a, b)] for name, (a, b) in SPLITS.items()}


def main() -> None:
    set_seed()
    data = load()
    parts = temporal_split(data)
    for name, part in parts.items():
        print(f"{name}: {len(part)} informes, prevalencia {part[CATEGORIES].mean().round(2).to_dict()}")

    tr, va, te = parts["train"], parts["val"], parts["test"]
    best_C = select_C(pd.concat([tr, va])["text"], pd.concat([tr, va])[CATEGORIES].values, make_model, C_GRID)

    rows, auc_rows = [], []
    model = make_model(best_C).fit(tr["text"], tr[CATEGORIES].values)
    for name, part in parts.items():
        summary, auc = metrics(part[CATEGORIES].values, model.predict_proba(part["text"]))
        rows.append({"evaluacion": "temporal", "split": name, "n": len(part), **summary})
        auc_rows.append({"evaluacion": "temporal", "split": name, **auc})

    # Validación cruzada estratificada multietiqueta
    Y = data[CATEGORIES].values
    cv = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(Y.shape)
    for fold, (i_tr, i_te) in enumerate(cv.split(data, Y)):
        fold_model = make_model(best_C).fit(data["text"].iloc[i_tr], Y[i_tr])
        oof[i_te] = fold_model.predict_proba(data["text"].iloc[i_te])
        train_summary, _ = metrics(Y[i_tr], fold_model.predict_proba(data["text"].iloc[i_tr]))
        rows.append({"evaluacion": "cv", "split": f"train_fold{fold}", "n": len(i_tr), **train_summary})
    summary, auc = metrics(Y, oof)
    rows.append({"evaluacion": "cv", "split": "out-of-fold", "n": len(Y), **summary})
    auc_rows.append({"evaluacion": "cv", "split": "out-of-fold", **auc})

    out = pd.DataFrame(rows)
    out.to_csv("reports/text_baseline_metrics.csv", index=False)
    pd.DataFrame(auc_rows).to_csv("reports/text_baseline_auc_per_label.csv", index=False)
    np.save("reports/text_baseline_oof.npy", oof)
    print(out.round(3).to_string(index=False))
    print(pd.DataFrame(auc_rows).round(2).to_string(index=False))

    # Modelo final para la XAI: train + validación (el test temporal queda sin tocar)
    final = make_model(best_C).fit(pd.concat([tr, va])["text"], pd.concat([tr, va])[CATEGORIES].values)
    joblib.dump(final, "models/text_baseline.joblib")


if __name__ == "__main__":
    main()
