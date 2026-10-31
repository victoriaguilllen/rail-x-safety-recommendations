"""XAI global del baseline TF-IDF: términos que más empujan cada categoría y detección de atajos.

Un término es candidato a atajo si no describe el contenido técnico sino el contexto del informe:
- organismos / operadores (adif, renfe, feve, dirección general de ferrocarriles, ciaf, aesf...)
- topónimos (provincias, comunidades, estaciones)
- números y años
- frases de plantilla que cambian con la época del informe

Uso:
    python -m src.xai.text_global

Salidas: reports/text_baseline_top_terms.csv, reports/figures/text_baseline_terms_<Ck>.png
"""

import re

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.labeling.agreement import CATEGORIES

CATEGORY_NAMES = {
    "C1": "Infraestructura y vía", "C2": "Señalización y protección", "C3": "Material rodante",
    "C4": "Formación y competencias", "C5": "Procedimientos y normativa", "C6": "SGS y organización",
    "C7": "Pasos a nivel y terceros",
}
SHORTCUT_PATTERNS = {
    "organismo/operador": r"\b(adif|renfe|feve|fgc|euskotren|dgf|ciaf|aesf|aitat|ministerio|fomento|direccion general"
                          r"|ferrocarriles|subdireccion|secretaria|transportes|operadora|viajeros|mercancias)\b",
    "numero/año": r"\d",
    "topónimo": r"\b(madrid|barcelona|valencia|sevilla|asturias|cantabria|galicia|cataluna|leon|vizcaya|bilbao"
                r"|malaga|zaragoza|murcia|alicante|cordoba|toledo|tarragona|girona|lleida|coruna|pontevedra)\b",
    "plantilla": r"\b(informe|definitivo|final|antecedentes|equipo investigador|investigacion del accidente)\b",
}
TOP = 20


def shortcut_type(term: str) -> str:
    for kind, pattern in SHORTCUT_PATTERNS.items():
        if re.search(pattern, term):
            return kind
    return ""


def main() -> None:
    model = joblib.load("models/text_baseline.joblib")
    tfidf, ovr = model.steps[0][1], model.steps[1][1]
    vocab = tfidf.get_feature_names_out()

    rows = []
    for k, cat in enumerate(CATEGORIES):
        coefs = pd.Series(ovr.estimators_[k].coef_[0], index=vocab).sort_values(ascending=False)
        top = coefs.head(TOP)
        for rank, (term, w) in enumerate(top.items(), 1):
            rows.append({"categoria": cat, "rank": rank, "termino": term, "coef": w, "atajo": shortcut_type(term)})

        fig, ax = plt.subplots(figsize=(6, 5.5))
        colors = ["#c0392b" if shortcut_type(t) else "#2c6fbb" for t in top.index[::-1]]
        ax.barh(top.index[::-1], top.values[::-1], color=colors)
        ax.set_title(f"{cat} · {CATEGORY_NAMES[cat]}\n(rojo = posible atajo)")
        ax.set_xlabel("coeficiente (regresión logística)")
        fig.tight_layout()
        fig.savefig(f"reports/figures/text_baseline_terms_{cat}.png", dpi=150)
        plt.close(fig)

    out = pd.DataFrame(rows)
    out.to_csv("reports/text_baseline_top_terms.csv", index=False)
    share = out.groupby("categoria")["atajo"].apply(lambda s: (s != "").mean()).round(2)
    print("Fracción del top-20 que son posibles atajos:"); print(share.to_string())
    for cat in CATEGORIES:
        terms = out[out["categoria"] == cat]
        print(f"\n{cat} {CATEGORY_NAMES[cat]}: " + ", ".join(
            f"{t}{'*' if a else ''}" for t, a in zip(terms["termino"].head(12), terms["atajo"].head(12))))


if __name__ == "__main__":
    main()
