"""Prepara la muestra estratificada de recomendaciones para la anotación manual.

Estratos por año del suceso: 2006-2009, 2010-2013, 2014-2017, 2018+. Se eligen informes
(no recomendaciones sueltas) para poder calcular después el acuerdo también a nivel de informe.
Angrois (ES-2566) se incluye siempre.

Uso:
    python -m src.labeling.make_sample --n-reports 70

Salida:
    data/processed/to_annotate.csv  (columnas label_main, label_secondary y annotator_note vacías)
"""

import argparse
from pathlib import Path

import pandas as pd

from src.utils.seed import SEED

ERAIL = Path("data/raw/era/erail_database.xlsx")
OUT = Path("data/processed/to_annotate.csv")
ANGROIS = "ES-2566"
STRATA = [2006, 2010, 2014, 2018, 2100]


def load_spanish_recommendations() -> pd.DataFrame:
    inv = pd.read_excel(ERAIL, sheet_name="Investigations")
    rec = pd.read_excel(ERAIL, sheet_name="Safety recommendations")
    es = inv[inv["Country"] == "Spain"][["ERAIL Occurrence", "Title", "Date of occurrence"]]
    es = es.rename(columns={"ERAIL Occurrence": "occurrence_id", "Date of occurrence": "occ_date"})
    es["year"] = pd.to_datetime(es["occ_date"], errors="coerce").dt.year

    rec = rec.rename(columns={"NEW Recommendation ID": "rec_id", "Occurrence": "occurrence_id",
                              "Recommendations text": "text"})
    rec["occurrence_id"] = rec["occurrence_id"].astype(str).str.upper()
    return rec[["rec_id", "occurrence_id", "text"]].merge(es, on="occurrence_id", how="inner")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-reports", type=int, default=70)
    args = parser.parse_args()

    recs = load_spanish_recommendations()
    reports = recs.drop_duplicates("occurrence_id")[["occurrence_id", "year"]]
    reports["stratum"] = pd.cut(reports["year"], STRATA, right=False, labels=["2006-09", "2010-13", "2014-17", "2018+"])

    # Mismo número de informes por estrato (o todos, si el estrato tiene menos)
    per_stratum = args.n_reports // len(STRATA[:-1])
    candidates = reports[reports["occurrence_id"] != ANGROIS]
    chosen = pd.concat(g.sample(min(len(g), per_stratum), random_state=SEED)
                       for _, g in candidates.groupby("stratum", observed=True))
    ids = set(chosen["occurrence_id"]) | {ANGROIS}

    sample = recs[recs["occurrence_id"].isin(ids)].sort_values(["year", "rec_id"])
    sample = sample.assign(label_main="", label_secondary="", annotator_note="")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUT, index=False)

    print(f"{sample['occurrence_id'].nunique()} informes, {len(sample)} recomendaciones -> {OUT}")
    print(chosen["stratum"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
