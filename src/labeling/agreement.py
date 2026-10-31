"""Acuerdo anotación manual vs LLM y construcción de labels.csv (sección 4.3, pasos 4 y 5).

Kappa de Cohen:
- a nivel de recomendación, sobre la categoría principal (una sola etiqueta por recomendación);
- a nivel de informe y por categoría: para cada Ck, ¿el informe tiene esa categoría sí/no?
  Es el formato multietiqueta que usará el modelo.

Etiquetas finales: manuales donde existan; LLM en el resto. Se guarda el origen.

Uso:
    python -m src.labeling.agreement

Entradas:
    data/processed/to_annotate.csv     (tu anotación manual, columnas label_main / label_secondary rellenas)
    data/processed/labels_recs_llm.csv (salida de llm_label.py)
Salidas:
    data/processed/labels_recs.csv     (por recomendación, con columna source)
    data/processed/labels.csv          (por informe, una columna 0/1 por categoría, con columna source)
    reports/kappa.csv
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

MANUAL = Path("data/processed/to_annotate.csv")
LLM = Path("data/processed/labels_recs_llm.csv")
OUT_RECS = Path("data/processed/labels_recs.csv")
OUT_REPORTS = Path("data/processed/labels.csv")
OUT_KAPPA = Path("reports/kappa.csv")
CATEGORIES = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]


def to_report_level(recs: pd.DataFrame) -> pd.DataFrame:
    """Un informe tiene Ck si alguna de sus recomendaciones la tiene como principal o secundaria."""
    long = pd.concat([recs[["occurrence_id", "label_main"]].rename(columns={"label_main": "label"}),
                      recs[["occurrence_id", "label_secondary"]].rename(columns={"label_secondary": "label"})])
    long = long[long["label"].isin(CATEGORIES)]
    wide = pd.crosstab(long["occurrence_id"], long["label"]).clip(upper=1)
    wide = wide.reindex(index=recs["occurrence_id"].unique(), columns=CATEGORIES, fill_value=0)
    return wide.fillna(0).astype(int)


def main() -> None:
    manual = pd.read_csv(MANUAL).dropna(subset=["label_main"]) if MANUAL.exists() else pd.DataFrame()
    if manual.empty:
        # sin anotación manual no hay kappa ni labels.csv: build_dataset usa entonces las etiquetas LLM
        print(f"{MANUAL} no tiene anotaciones (columna label_main vacía): no se calcula el kappa ni labels.csv")
        return
    llm = pd.read_csv(LLM)

    both = manual.merge(llm, on="rec_id", suffixes=("_manual", "_llm"))
    rows = [{"nivel": "recomendación", "categoria": "principal (multiclase)", "n": len(both),
             "kappa": cohen_kappa_score(both["label_main_manual"], both["label_main_llm"])}]

    ids = manual["occurrence_id"].unique()
    rep_manual = to_report_level(manual)
    rep_llm = to_report_level(llm[llm["occurrence_id"].isin(ids)]).reindex(rep_manual.index, fill_value=0)
    for c in CATEGORIES:
        rows.append({"nivel": "informe", "categoria": c, "n": len(rep_manual),
                     "prevalencia_manual": rep_manual[c].mean(),
                     "kappa": cohen_kappa_score(rep_manual[c], rep_llm[c])})
    kappa = pd.DataFrame(rows)
    OUT_KAPPA.parent.mkdir(parents=True, exist_ok=True)
    kappa.to_csv(OUT_KAPPA, index=False)
    print(kappa.round(3).to_string(index=False))

    # Etiquetas finales: prevalece la manual
    final = pd.concat([manual.assign(source="manual"), llm[~llm["rec_id"].isin(manual["rec_id"])]])
    final = final[["rec_id", "occurrence_id", "label_main", "label_secondary", "source"]]
    final.to_csv(OUT_RECS, index=False)

    reports = to_report_level(final)
    reports["source"] = ["manual" if i in set(ids) else "llm" for i in reports.index]
    reports.to_csv(OUT_REPORTS)
    print(f"\n{len(final)} recomendaciones -> {OUT_RECS}\n{len(reports)} informes -> {OUT_REPORTS}")


if __name__ == "__main__":
    main()
