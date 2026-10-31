"""Insights de dominio del módulo B (sección 7.2 de la especificación).

1. Evolución temporal: prevalencia de cada categoría de recomendación por periodo.
2. Recomendaciones recurrentes: pares de recomendaciones de investigaciones distintas, separadas al menos
   2 años, con texto casi idéntico (coseno TF-IDF >= 0,6). Que se repita la misma recomendación años después
   puede indicar que la primera no se implementó, o que es una fórmula de plantilla. Hay que leerlas.
3. Huecos: informes cuyo texto (hechos, análisis, causas) apunta con fuerza a una categoría (probabilidad
   out-of-fold del modelo de embeddings >= 0,7) sin que la CIAF emitiera ninguna recomendación de esa
   categoría. Se adjunta el fragmento que más empuja la predicción como evidencia para revisar a mano.
   Un "hueco" es un candidato, no una conclusión: también puede ser un error del modelo o de la etiqueta.

Uso:
    python -m src.xai.text_insights

Salidas:
    reports/text_category_evolution.csv, reports/figures/text_category_evolution.png
    reports/text_recurrent_recommendations.csv
    reports/text_gaps.csv
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import ANGROIS
from src.xai.text_global import CATEGORY_NAMES
from src.xai.text_local import TextExplainer

ERAIL = "data/raw/era/erail_database.xlsx"
LABELS_RECS = "data/processed/labels_recs_llm.csv"
PERIODS = [(2006, 2009), (2010, 2012), (2013, 2015), (2016, 2018), (2019, 2021), (2022, 2026)]
SIM_THRESHOLD = 0.6
GAP_THRESHOLD = 0.7


def evolution(data: pd.DataFrame) -> pd.DataFrame:
    data = data.assign(periodo=pd.cut(data["year"], [a - 1 for a, _ in PERIODS] + [PERIODS[-1][1]],
                                      labels=[f"{a}-{b}" for a, b in PERIODS]))
    ev = data.groupby("periodo", observed=True)[CATEGORIES].mean()
    ev["n_informes"] = data.groupby("periodo", observed=True).size()
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in CATEGORIES:
        ax.plot(ev.index.astype(str), ev[c], marker="o", label=f"{c} {CATEGORY_NAMES[c]}")
    ax.set_ylabel("% de informes con la categoría")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Categorías de recomendación por periodo")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig("reports/figures/text_category_evolution.png", dpi=150)
    return ev


def recurrent(years: pd.Series) -> pd.DataFrame:
    recs = pd.read_excel(ERAIL, sheet_name="Safety recommendations")
    recs = recs.rename(columns={"NEW Recommendation ID": "rec_id", "Occurrence": "occurrence_id",
                                "Recommendations text": "text"})
    recs = recs[recs["occurrence_id"].astype(str).str.startswith("ES-") & recs["text"].notna()]
    recs = recs[recs["occurrence_id"] != ANGROIS].copy()
    labels = pd.read_csv(LABELS_RECS)[["rec_id", "label_main"]]
    recs = recs.merge(labels, on="rec_id", how="left")
    recs["year"] = recs["occurrence_id"].map(years)
    recs = recs.dropna(subset=["year"]).reset_index(drop=True)

    X = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), min_df=2).fit_transform(recs["text"])
    S = cosine_similarity(X)
    i, j = np.where(np.triu(S, 1) >= SIM_THRESHOLD)
    pairs = pd.DataFrame({"a": i, "b": j, "sim": S[i, j]})
    pairs = pairs[(recs.loc[pairs["a"], "occurrence_id"].values != recs.loc[pairs["b"], "occurrence_id"].values)
                  & (np.abs(recs.loc[pairs["a"], "year"].values - recs.loc[pairs["b"], "year"].values) >= 2)]
    # orden cronológico dentro del par: "antes" es la recomendación más antigua
    first = np.where(recs.loc[pairs["a"], "year"].values <= recs.loc[pairs["b"], "year"].values, pairs["a"], pairs["b"])
    second = np.where(first == pairs["a"].values, pairs["b"], pairs["a"])
    out = pd.DataFrame({
        "similitud": pairs["sim"].values,
        "rec_antes": recs.loc[first, "rec_id"].values, "año_antes": recs.loc[first, "year"].values.astype(int),
        "rec_despues": recs.loc[second, "rec_id"].values, "año_despues": recs.loc[second, "year"].values.astype(int),
        "categoria": recs.loc[second, "label_main"].values,
        "texto_antes": recs.loc[first, "text"].str[:300].values,
        "texto_despues": recs.loc[second, "text"].str[:300].values,
    }).sort_values("similitud", ascending=False)
    out.attrs["n_recs"] = len(recs)
    out.attrs["n_repeated"] = out["rec_despues"].nunique()
    return out


def gaps(ex: TextExplainer) -> pd.DataFrame:
    keep = (ex.data["occurrence_id"] != ANGROIS).values
    data = ex.data[keep].reset_index(drop=True)
    oof = np.load("reports/text_embeddings_oof.npy")  # mismo orden que data (ver train_embeddings.py)
    assert oof.shape == (len(data), len(CATEGORIES)), "OOF desactualizado: vuelve a ejecutar train_embeddings"
    rows = []
    for k, c in enumerate(CATEGORIES):
        for d in np.flatnonzero((oof[:, k] >= GAP_THRESHOLD) & (data[c].values == 0)):
            oid = data["occurrence_id"].iloc[d]
            cc = ex.chunk_contributions(oid)
            emitted = ", ".join(x for x in CATEGORIES if data[x].iloc[d]) or "ninguna"
            rows.append({"categoria": c, "occurrence_id": oid, "year": data["year"].iloc[d],
                         "p_oof": oof[d, k], "categorias_emitidas": emitted,
                         "fragmento_evidencia": cc.loc[cc[c].idxmax(), "texto"][:600]})
    return pd.DataFrame(rows).sort_values(["categoria", "p_oof"], ascending=[True, False])


def main() -> None:
    ex = TextExplainer()
    data = ex.data[ex.data["occurrence_id"] != ANGROIS]

    ev = evolution(data)
    ev.to_csv("reports/text_category_evolution.csv")
    print("1. Evolución (fracción de informes con cada categoría):")
    print(ev.round(2).to_string())

    rec = recurrent(ex.data.set_index("occurrence_id")["year"])
    rec.to_csv("reports/text_recurrent_recommendations.csv", index=False)
    print(f"\n2. Recomendaciones recurrentes: {len(rec)} pares; {rec.attrs['n_repeated']} de "
          f"{rec.attrs['n_recs']} recomendaciones repiten otra de >= 2 años antes")
    print(rec.groupby("categoria").size().to_string())
    print(rec.head(5)[["similitud", "rec_antes", "año_antes", "rec_despues", "año_despues", "categoria"]].round(2).to_string(index=False))

    gp = gaps(ex)
    gp.to_csv("reports/text_gaps.csv", index=False)
    print(f"\n3. Huecos candidatos (p_oof >= {GAP_THRESHOLD} y sin recomendación de la categoría): {len(gp)}")
    print(gp.groupby("categoria").size().to_string())


if __name__ == "__main__":
    main()
