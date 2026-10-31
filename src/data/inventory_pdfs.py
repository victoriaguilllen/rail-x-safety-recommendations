"""Inventario de calidad de los PDFs descargados: páginas, texto extraíble, idioma.

Sirve para el informe de viabilidad de la fase 1 y para decidir si hace falta OCR.

Uso:
    python -m src.data.inventory_pdfs

Salida:
    data/interim/es_pdf_inventory.csv
"""

import re
from pathlib import Path

import pandas as pd
import pymupdf

INDEX = Path("data/interim/es_corpus_index.csv")
OUT = Path("data/interim/es_pdf_inventory.csv")
MIN_CHARS_PER_PAGE = 200  # por debajo, la página probablemente es una imagen escaneada

ES_WORDS = {"del", "las", "los", "que", "por", "una", "accidente", "tren", "estación"}
EN_WORDS = {"the", "and", "of", "which", "accident", "train", "station", "was"}


def language(text: str) -> str:
    tokens = re.findall(r"[a-záéíóúñ]+", text.lower())
    es = sum(t in ES_WORDS for t in tokens)
    en = sum(t in EN_WORDS for t in tokens)
    if es + en == 0:
        return "unknown"
    return "es" if es > en else "en"


def inspect(path: str) -> dict:
    doc = pymupdf.open(path)
    chars = [len(page.get_text().strip()) for page in doc]
    text = " ".join(page.get_text() for page in doc)
    return {
        "pages": len(doc),
        "chars": sum(chars),
        "scanned_pages": sum(c < MIN_CHARS_PER_PAGE for c in chars),
        "language": language(text),
        # Indicadores de que el informe contiene una sección de recomendaciones
        "has_recommendations": bool(re.search(r"recomendaci[oó]n|recommendation", text, re.I)),
    }


def main() -> None:
    index = pd.read_csv(INDEX)
    stats = [inspect(p) if isinstance(p, str) and Path(p).exists() else {} for p in index["local_path"]]
    out = pd.concat([index, pd.DataFrame(stats)], axis=1)
    out["needs_ocr"] = out["scanned_pages"] > out["pages"] / 2
    out.to_csv(OUT, index=False)
    print(out[["pages", "chars"]].describe().round(0).to_string())
    print(f"\nNecesitan OCR: {out['needs_ocr'].sum()}")
    print(out["language"].value_counts().to_string())
    print(f"Inventario: {OUT}")


if __name__ == "__main__":
    main()
