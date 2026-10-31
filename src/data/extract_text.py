"""Extrae y limpia el texto de los PDFs de la CIAF.

Limpieza:
- Cabeceras y pies: líneas que se repiten en más de la mitad de las páginas
  (p. ej. "Investigación del accidente nº 54/2006 ocurrido el 01.12.2006" o el nombre del ministerio).
- Numeración de página: "Pág. 2 de 8", "Page 2 of 110".
- Índice: líneas con puntos de relleno y número de página ("1. RESUMEN ........ 8").

Uso:
    python -m src.data.extract_text

Salida:
    data/interim/text/<nombre del pdf>.txt
"""

import re
from collections import Counter
from pathlib import Path

import pymupdf
from tqdm import tqdm

PDF_DIR = Path("data/raw/es/pdf")
OUT_DIR = Path("data/interim/text")

PAGE_NUMBER = re.compile(r"^\s*(p[áa]g(ina)?\.?|page)\s*\d+\s*(de|of)\s*\d+\s*$", re.I)
TOC_LINE = re.compile(r"\.{5,}\s*\d+\s*$")
NUMBER_ONLY = re.compile(r"^\s*\d{1,2}(\.\d{1,2})*\.?\s*-?\s*$")


def normalize(line: str) -> str:
    """Forma comparable de una línea: sin espacios repetidos y sin números (cambian de página a página)."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def clean_pages(pages: list[str]) -> str:
    # Primero se unen los encabezados partidos: si no, las líneas "1.", "2."... se normalizan todas a "#."
    # y el filtro de líneas repetidas las borra como si fueran cabeceras
    lines_per_page = [join_split_headings([l for l in p.split("\n") if l.strip()]) for p in pages]
    # Líneas repetidas en más de la mitad de las páginas = cabeceras o pies
    counts = Counter(n for lines in lines_per_page for n in {normalize(l) for l in lines})
    threshold = max(2, len(pages) / 2)
    repeated = {n for n, c in counts.items() if c >= threshold}

    kept = []
    for lines in lines_per_page:
        for line in lines:
            if normalize(line) in repeated or PAGE_NUMBER.match(line) or TOC_LINE.search(line):
                continue
            kept.append(line.rstrip())
    return "\n".join(kept)


def join_split_headings(lines: list[str]) -> list[str]:
    """Une "1." + "RESUMEN" en "1. RESUMEN": en los informes desde ~2010 el número va en su propia línea."""
    out = []
    for line in lines:
        if out and NUMBER_ONLY.match(out[-1]):
            out[-1] = out[-1].strip() + " " + line.strip()
        else:
            out.append(line)
    return out


def extract(pdf_path: Path) -> str:
    doc = pymupdf.open(pdf_path)
    return clean_pages([page.get_text() for page in doc])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    for pdf in tqdm(pdfs, desc="Extrayendo texto"):
        out = OUT_DIR / (pdf.stem + ".txt")
        if not out.exists():
            out.write_text(extract(pdf))
    print(f"{len(pdfs)} PDFs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
