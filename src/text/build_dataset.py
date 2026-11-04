"""Construye el dataset del módulo B: un informe por investigación, texto de entrada + etiquetas.

Entrada del modelo = resumen + hechos + análisis + causas (NUNCA recomendaciones ni preámbulo).

Si una investigación tiene varios PDFs (duplicados "_0", versiones inglesas, notas de avance) se elige:
1. informe final (no nota de avance), 2. en español, 3. el más largo.
La versión inglesa de Angrois se conserva aparte para el caso de estudio.

Solo entran investigaciones con recomendaciones en ERAIL (las etiquetas salen de ellas). Un informe
cuyas recomendaciones son todas NINGUNA tiene todas las etiquetas a 0.

Uso:
    python -m src.text.build_dataset

Salida:
    data/processed/text_dataset.parquet  (occurrence_id, year, file, language, text, n_words, C1..C7, label_source)
"""

from pathlib import Path

import pandas as pd

from src.labeling.agreement import CATEGORIES
from src.text.clean import clean_recommendations

INDEX = Path("data/interim/es_pdf_inventory.csv")
SECTIONS = Path("data/interim/es_sections.jsonl")
LABELS = Path("data/processed/labels.csv")
LABELS_LLM = Path("data/processed/labels_recs_llm.csv")
ERAIL = Path("data/raw/era/erail_database.xlsx")
OUT = Path("data/processed/text_dataset.parquet")
INPUT_SECTIONS = ["sec_resumen", "sec_hechos", "sec_analisis", "sec_causas"]


def report_labels() -> pd.DataFrame:
    """labels.csv si ya existe (tras el acuerdo manual/LLM); si no, se agregan las etiquetas del LLM."""
    if LABELS.exists():
        return pd.read_csv(LABELS, index_col=0)
    from src.labeling.agreement import to_report_level
    labels = to_report_level(pd.read_csv(LABELS_LLM))
    labels["source"] = "llm"
    return labels


def main() -> None:
    index = pd.read_csv(INDEX)
    index = index[index["match_method"].isin(["id", "date", "date+location"])].copy()
    index["file"] = index["local_path"].map(lambda p: Path(p).stem)
    # "RS-*": resoluciones del Pleno de la CIAF que solo aprueban recomendaciones (sin hechos ni análisis)
    index = index[~index["filename"].str.startswith("RS-")]

    sections = pd.read_json(SECTIONS, lines=True)
    for col in INPUT_SECTIONS:
        if col not in sections:
            sections[col] = None
    sections["text"] = sections[INPUT_SECTIONS].fillna("").agg("\n".join, axis=1).str.strip()
    # referencias y bloques que repiten las recomendaciones fuera de su sección (son la etiqueta): ver src/text/clean.py
    sections["text"] = sections["text"].map(clean_recommendations)
    sections["n_words"] = sections["text"].str.split().str.len()

    docs = index.merge(sections[["file", "text", "n_words"]], on="file", how="inner")
    docs = docs[docs["n_words"] > 50]  # descarta escaneados sin texto
    docs["is_spanish"] = docs["language"].eq("es")
    docs = docs.sort_values(["is_interim", "is_spanish", "n_words"], ascending=[True, False, False])
    docs = docs.drop_duplicates("occurrence_id")

    inv = pd.read_excel(ERAIL, sheet_name="Investigations")
    inv = inv[inv["Country"] == "Spain"].drop_duplicates("ERAIL Occurrence")
    years = pd.to_datetime(inv.set_index("ERAIL Occurrence")["Date of occurrence"], errors="coerce").dt.year

    labels = report_labels().rename(columns={"source": "label_source"})
    data = docs.merge(labels, left_on="occurrence_id", right_index=True, how="inner")
    data["year"] = data["occurrence_id"].map(years).astype(int)
    data = data[["occurrence_id", "year", "file", "language", "text", "n_words", *CATEGORIES, "label_source"]]
    data = data.sort_values("year").reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT, index=False)

    print(f"{len(data)} informes con texto y etiquetas -> {OUT}")
    print(f"Idiomas: {data['language'].value_counts().to_dict()}")
    print(f"Palabras por informe: mediana {data['n_words'].median():.0f}, máx {data['n_words'].max()}")
    print(data[CATEGORIES].sum().to_string())
    missing = sorted(set(labels.index) - set(data["occurrence_id"]))
    print(f"Investigaciones con etiquetas pero sin texto utilizable: {len(missing)}")


if __name__ == "__main__":
    main()
