"""Mejora del modelo guiada por la XAI (sección 7.1): enmascarar atajos y reentrenar el baseline TF-IDF.

text_global.py muestra que parte de los términos con más peso no describen el contenido técnico sino el
contexto del informe (años, PK, identificadores de señal, operadores, lugares). Aquí se sustituyen por
marcadores genéricos y se repite exactamente el mismo protocolo (C por CV en train+val, split temporal,
CV out-of-fold) para comparar antes/después.

Con --embeddings repite el experimento con el modelo principal (e5 + LR). Integrated Gradients sobre Angrois
mostró que este modelo también se apoya en topónimos e identificadores (notebooks/05_angrois.ipynb).
El texto enmascarado se codifica en una caché aparte (~10 min la primera vez).

Uso:
    python -m src.text.mask_shortcuts
    python -m src.text.mask_shortcuts --embeddings

Salidas:
    reports/text_masking_before_after.csv
    reports/text_masked_top_terms.csv
    reports/text_masking_embeddings_before_after.csv   (con --embeddings)
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import C_GRID, load, make_model, metrics, select_C, temporal_split
from src.utils.seed import SEED, set_seed
from src.xai.text_global import TOP, shortcut_type

PROVINCES = (
    "alava|albacete|alicante|almeria|asturias|avila|badajoz|baleares|barcelona|burgos|caceres|cadiz|cantabria"
    "|castellon|ciudad real|cordoba|coruna|cuenca|girona|gerona|granada|guadalajara|guipuzcoa|gipuzkoa|huelva"
    "|huesca|jaen|leon|lerida|lleida|la rioja|logrono|lugo|madrid|malaga|murcia|navarra|pamplona|ourense|orense"
    "|palencia|las palmas|pontevedra|salamanca|segovia|sevilla|soria|tarragona|tenerife|teruel|toledo|valencia"
    "|valladolid|vizcaya|bizkaia|bilbao|zamora|zaragoza|santander|oviedo|gijon|vigo|santiago|ourense"
    "|andalucia|aragon|cataluna|catalunya|galicia|extremadura|castilla|euskadi|pais vasco"
)
MASKS = [
    # cualquier palabra con dígitos: años, fechas, PK, km/h, identificadores de señal (S1, E2'...), trenes
    (r"\b\w*\d[\w.,'/:-]*", " NUM "),
    (r"\b(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre)\b", " MES "),
    (r"\b(adif|renfe|feve|fgc|euskotren|dgf|ciaf|aesf|aitat|serveis ferroviaris|ffcc|fgv|sfm|tram)\b", " ORG "),
    (rf"\b({PROVINCES})\b", " LUGAR "),
]


def strip_accents(text: str) -> str:
    return text.translate(str.maketrans("áéíóúüñÁÉÍÓÚÜÑ", "aeiouunAEIOUUN"))


def mask(text: str) -> str:
    text = strip_accents(text.lower())
    for pattern, repl in MASKS:
        text = re.sub(pattern, repl, text)
    return re.sub(r"[ \t]+", " ", text)


def evaluate(data: pd.DataFrame, label: str) -> tuple[list[dict], object]:
    parts = temporal_split(data)
    tr, va, te = parts["train"], parts["val"], parts["test"]
    trva = pd.concat([tr, va])
    best_C = select_C(trva["text"], trva[CATEGORIES].values, make_model, C_GRID)
    model = make_model(best_C).fit(tr["text"], tr[CATEGORIES].values)
    rows = []
    for name, part in parts.items():
        s, _ = metrics(part[CATEGORIES].values, model.predict_proba(part["text"]))
        rows.append({"texto": label, "evaluacion": "temporal", "split": name, "C": best_C, **s})
    Y = data[CATEGORIES].values
    oof = np.zeros(Y.shape)
    for i_tr, i_te in MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(data, Y):
        oof[i_te] = make_model(best_C).fit(data["text"].iloc[i_tr], Y[i_tr]).predict_proba(data["text"].iloc[i_te])
    s, _ = metrics(Y, oof)
    rows.append({"texto": label, "evaluacion": "cv", "split": "out-of-fold", "C": best_C, **s})
    final = make_model(best_C).fit(trva["text"], trva[CATEGORIES].values)
    return rows, final


def top_terms(model) -> pd.DataFrame:
    tfidf, ovr = model.steps[0][1], model.steps[1][1]
    vocab = tfidf.get_feature_names_out()
    rows = []
    for k, cat in enumerate(CATEGORIES):
        coefs = pd.Series(ovr.estimators_[k].coef_[0], index=vocab).nlargest(TOP)
        rows += [{"categoria": cat, "rank": r, "termino": t, "coef": w, "atajo": shortcut_type(t)}
                 for r, (t, w) in enumerate(coefs.items(), 1)]
    return pd.DataFrame(rows)


def embeddings_before_after() -> None:
    from src.text.train_baseline import ANGROIS, DATA
    from src.text.train_embeddings import doc_vectors, encode_corpus
    from src.text.train_embeddings import evaluate as evaluate_emb

    full = pd.read_parquet(DATA)
    keep = (full["occurrence_id"] != ANGROIS).values
    rows = []
    for label, frame, cache in [("original", full, None),
                                ("enmascarado", full.assign(text=full["text"].map(mask)),
                                 Path("data/interim/chunk_embeddings_masked.npz"))]:
        emb, doc_index, _ = encode_corpus(frame, cache) if cache else encode_corpus(frame)
        X = doc_vectors(emb, doc_index, len(frame))[keep]
        r, _, _, best_C = evaluate_emb(X, frame[keep].reset_index(drop=True))
        rows += [{"texto": label, "C": best_C, **x} for x in r if not x["split"].startswith("train_fold")]
    out = pd.DataFrame(rows)
    out.to_csv("reports/text_masking_embeddings_before_after.csv", index=False)
    print(out.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", action="store_true")
    args = parser.parse_args()
    set_seed()
    if args.embeddings:
        embeddings_before_after()
        return
    data = load()
    masked = data.assign(text=data["text"].map(mask))
    print("Ejemplo:", masked["text"].iloc[100][:300].replace("\n", " "))

    rows_before, model_before = evaluate(data, "original")
    rows_after, model_after = evaluate(masked, "enmascarado")
    out = pd.DataFrame(rows_before + rows_after)
    out.to_csv("reports/text_masking_before_after.csv", index=False)
    print(out.round(3).to_string(index=False))

    tb, ta = top_terms(model_before), top_terms(model_after)
    ta.to_csv("reports/text_masked_top_terms.csv", index=False)
    # los marcadores (num, lugar...) que siguen en el top indican que el contexto aún pesa
    markers = ta["termino"].str.contains(r"\b(num|mes|org|lugar)\b")
    print(f"\nTérminos de atajo en el top-{TOP}: antes {(tb['atajo'] != '').sum()}, "
          f"después {(ta['atajo'] != '').sum()} (marcadores en el top: {markers.sum()})")
    for cat in CATEGORIES:
        print(f"{cat}: " + ", ".join(ta[ta["categoria"] == cat]["termino"].head(10)))


if __name__ == "__main__":
    main()
