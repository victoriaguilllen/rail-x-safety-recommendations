"""Insights de dominio del módulo B (sección 7.2 de la especificación).

1. Evolución temporal: prevalencia de cada categoría de recomendación por periodo.
2. Recomendaciones recurrentes: pares de recomendaciones de investigaciones distintas, separadas al menos
   2 años, con texto casi idéntico (coseno TF-IDF >= 0,6). Que se repita la misma recomendación años después
   puede indicar que la primera no se implementó, o que es una fórmula de plantilla. Hay que leerlas.
2b. Lo mismo con el texto en español de la sección de recomendaciones de los PDFs (los resúmenes de ERAIL
   resultaron ser en buena parte plantillas). Se agrupan en familias (componentes conexas de pares similares).
2c. Reiteraciones explícitas: recomendaciones que la propia CIAF declara reiteradas ("se reitera la recomendación
   del expediente ...", "insistir en la implementación ..."), con los expedientes citados.
3. Huecos: informes cuyo texto (hechos, análisis, causas) apunta con fuerza a una categoría (probabilidad
   out-of-fold del modelo de embeddings >= 0,7) sin que la CIAF emitiera ninguna recomendación de esa
   categoría. Se adjunta el fragmento que más empuja la predicción como evidencia para revisar a mano.
   Un "hueco" es un candidato, no una conclusión: también puede ser un error del modelo o de la etiqueta.

Uso:
    python -m src.xai.text_insights

Salidas:
    reports/text_category_evolution.csv, reports/figures/text_category_evolution.png
    reports/text_recurrent_recommendations.csv  (resúmenes de ERAIL, en inglés)
    reports/text_recurrent_families_es.csv      (texto en español de los PDFs, por familias)
    reports/text_explicit_reiterations.csv
    reports/text_gaps.csv
"""

import re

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


REC_NUMBER = re.compile(r"\b\d{1,3}\s*/\s*(?:\d{2}|\d{4})\s*-\s*\d{1,2}\b")  # 34/14-1, 09/2021 - 1
REC_END = re.compile(r"comentarios y sugerencias|^\s*madrid,|^\s*en madrid|\bmadrid,\s*(a\s+)?\d{1,2} de|\banexo", re.I | re.M)
REC_NOISE = re.compile(r"\b(destinatario|implementador|final|n[uú]mero|recomendaci[oó]n(es)?( finales)?|\d+\.\s*recomendaciones)\b",
                       re.I)
SECTIONS = "data/interim/es_sections.jsonl"
MIN_WORDS = 8
MAX_WORDS = 300  # unidades más largas = sección mal segmentada (arrastra el informe)
# destinatarios e implementadores que aparecen en las tablas de recomendaciones (no son contenido)
ADDRESSEES = re.compile(
    r"\b(agencia estatal de seguridad ferroviaria|direcci[oó]n general de ferrocarriles|ministerio de \w+"
    r"|ayuntamiento de [\wÁÉÍÓÚáéíóúñÑ' -]{2,30}?(?=\s[A-ZÁÉÍÓÚ]|$)|adif( alta velocidad)?"
    r"|renfe( operadora| viajeros| mercanc[ií]as| fabricaci[oó]n y mantenimiento)?|aesf|dgf|feve|fgc"
    r"|continental rail|acciona rail|comsa rail|tracci[oó]n rail|captrain|alsa rail|logitren|transf(e|e)sa|ram)\b",
    re.I)
SIM_ES = 0.5


def split_recommendations(section: str) -> list[str]:
    """Recomendaciones individuales de la sección (por número de recomendación, o por frases si no lo hay)."""
    if not isinstance(section, str) or not section.strip():
        return []
    end = REC_END.search(section)
    section = section[:end.start()] if end else section
    text = re.sub(r"\s+", " ", section)
    parts = REC_NUMBER.split(text) if REC_NUMBER.search(text) else re.split(r"(?<=\.)\s+(?=[A-ZÁÉÍÓÚ])", text)
    out = []
    for p in parts:
        p = REC_NOISE.sub(" ", p)
        p = ADDRESSEES.sub(" ", p)
        p = re.sub(r"\(\s*\)", " ", p)
        p = re.sub(r"\s+", " ", p).strip(" .:-")
        if MIN_WORDS <= len(p.split()) <= MAX_WORDS:
            out.append(p)
    return list(dict.fromkeys(out))  # sin duplicados (el resumen repite a veces la sección)


def recurrent_spanish(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Familias de recomendaciones casi idénticas en investigaciones distintas, con el texto de los PDFs.

    Pares con coseno TF-IDF >= SIM_ES entre investigaciones distintas; las familias son las componentes
    conexas del grafo de pares. Se informan las que abarcan >= 3 investigaciones y >= 4 años.
    """
    from scipy.sparse.csgraph import connected_components

    sec = pd.read_json(SECTIONS, lines=True)[["file", "sec_recomendaciones"]]
    docs = data[["file", "occurrence_id", "year", *CATEGORIES]].merge(sec, on="file")
    recs = pd.DataFrame([{"occurrence_id": r.occurrence_id, "year": r.year, "texto": t}
                         for r in docs.itertuples() for t in split_recommendations(r.sec_recomendaciones)])
    X = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(recs["texto"])
    S = cosine_similarity(X)
    oid = recs["occurrence_id"].to_numpy(dtype=object)
    same = oid[:, None] == oid[None, :]
    A = (S >= SIM_ES) & ~same
    n, comp = connected_components(A, directed=False)
    recs["familia"] = comp
    labels = docs.set_index("occurrence_id")[CATEGORIES]
    rows = []
    for f, g in recs.groupby("familia"):
        inv = g["occurrence_id"].unique()
        if len(inv) < 3 or g["year"].max() - g["year"].min() < 4:
            continue
        cats = labels.loc[inv].mean()
        rows.append({"familia": f, "n_investigaciones": len(inv), "n_recomendaciones": len(g),
                     "año_min": int(g["year"].min()), "año_max": int(g["year"].max()),
                     "años": ", ".join(map(str, sorted(g["year"].unique()))),
                     "categoria_dominante": cats.idxmax(), "fraccion_categoria": round(cats.max(), 2),
                     "investigaciones": ", ".join(inv),
                     "ejemplo_antiguo": g.sort_values("year")["texto"].iloc[0][:300],
                     "ejemplo_reciente": g.sort_values("year")["texto"].iloc[-1][:300]})
    fam = pd.DataFrame(rows)
    if len(fam):
        fam = fam.sort_values(["n_investigaciones", "año_max"], ascending=False)
    recs.attrs["n_docs"] = recs["occurrence_id"].nunique()
    return recs, fam


REITERATION = re.compile(r"(se reitera|reiterar|reiteramos|reiteraci[oó]n|se insiste|insistir en|ya formulada"
                         r"|ya emitida|anteriormente formulada|recordar la recomendaci[oó]n)", re.I)
# referencia a una recomendación o expediente anterior: "expediente 24/11", "recomendación 32/11-1", "0045/2009"
PREVIOUS_REF = re.compile(r"(?:expediente|recomendaci[oó]n|informe)\s*(?:de la ciaf\s*)?(?:n[ºo°.]*\s*)?(\d{1,4}\s*/\s*\d{2,4}(?:\s*-\s*\d{1,2})?)", re.I)


def explicit_reiterations(data: pd.DataFrame) -> pd.DataFrame:
    """Menciones de reiteración en la sección de recomendaciones, clasificadas por tipo.

    - "reitera recomendación anterior": la CIAF repite o insiste en una recomendación previa y la cita
      (expediente o número de recomendación) o la nombra ("la recomendación general..."). Es la señal más
      directa de recomendaciones no implementadas.
    - "insiste en medidas existentes": "insistir en la aplicación de las medidas/normas..." sin citar una
      recomendación anterior.
    - "reiteración de accidentes": "dada la reiteración de accidentes en este tramo..." (sucesos repetidos).
    """
    sec = pd.read_json(SECTIONS, lines=True)[["file", "sec_recomendaciones"]]
    docs = data[["file", "occurrence_id", "year", *CATEGORIES]].merge(sec, on="file")
    rows = []
    for r in docs.itertuples():
        text = re.sub(r"\s+", " ", r.sec_recomendaciones) if isinstance(r.sec_recomendaciones, str) else ""
        for m in REITERATION.finditer(text):
            after = text[m.end(): m.end() + 200]
            refs = sorted({re.sub(r"\s", "", x) for x in PREVIOUS_REF.findall(after)})
            expr = m.group(0).lower()
            if expr.startswith("reiteraci") and re.match(r"\s*de (los )?(accidentes|sucesos|arrollamientos|incidentes)", after, re.I):
                kind = "reiteración de accidentes"
            elif refs or re.match(r"\s*(en )?(la |las )?(aplicaci[oó]n |implementaci[oó]n )?(de )?(la |las )?recomendaci", after, re.I):
                kind = "reitera recomendación anterior"
            elif expr in ("insistir en", "se insiste"):
                kind = "insiste en medidas existentes"
            else:
                kind = "otra"
            rows.append({"occurrence_id": r.occurrence_id, "year": r.year, "tipo": kind, "expresion": expr,
                         "referencias_citadas": ", ".join(refs),
                         "categorias_informe": ", ".join(c for c in CATEGORIES if getattr(r, c)),
                         "texto": (m.group(0) + after)[:250], "_key": after[:100]})
    out = pd.DataFrame(rows)
    if len(out):  # el resumen suele repetir la sección de recomendaciones
        out = out.drop_duplicates(["occurrence_id", "_key"]).drop(columns="_key")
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

    recs_es, fam = recurrent_spanish(data)
    fam.to_csv("reports/text_recurrent_families_es.csv", index=False)
    print(f"\n2b. Con el texto en español de los PDFs: {len(recs_es)} recomendaciones de {recs_es.attrs['n_docs']} "
          f"informes; {len(fam)} familias recurrentes (>= 3 investigaciones, >= 4 años)")
    if len(fam):
        print(fam[["n_investigaciones", "años", "categoria_dominante", "ejemplo_reciente"]].head(10).to_string(index=False))

    reit = explicit_reiterations(data)
    reit.to_csv("reports/text_explicit_reiterations.csv", index=False)
    if len(reit):
        print("\n2c. Menciones de reiteración en las recomendaciones, por tipo (informes distintos):")
        print(reit.groupby("tipo")["occurrence_id"].agg(["size", "nunique"]).rename(
            columns={"size": "menciones", "nunique": "informes"}).to_string())
        prev = reit[reit["tipo"] == "reitera recomendación anterior"]
        print(prev[["occurrence_id", "year", "referencias_citadas", "categorias_informe", "texto"]].to_string(index=False))

    gp = gaps(ex)
    gp.to_csv("reports/text_gaps.csv", index=False)
    print(f"\n3. Huecos candidatos (p_oof >= {GAP_THRESHOLD} y sin recomendación de la categoría): {len(gp)}")
    print(gp.groupby("categoria").size().to_string())


if __name__ == "__main__":
    main()
