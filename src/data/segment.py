"""Segmenta el texto limpio de cada informe en secciones canónicas.

Secciones canónicas:
    resumen, hechos, analisis, causas  -> entrada del modelo
    recomendaciones                    -> NO entra al modelo (es la etiqueta)
    preambulo, otros                   -> texto antes del primer encabezado / encabezados no reconocidos

Solo los encabezados de primer nivel ("3.-", "5.", "4 ") abren una sección nueva; los subapartados
("3.1 HECHOS") quedan dentro de la sección de su padre. Un encabezado es una línea corta que empieza
por un número y está en mayúsculas o contiene una palabra clave de sección.

"Comentarios y sugerencias particulares" se asigna a recomendaciones porque suele contener
propuestas: si entrara al modelo sería una fuga de la etiqueta.

Uso:
    python -m src.data.segment

Salida:
    data/interim/es_sections.jsonl   (una línea por informe)
"""

import json
import re
from pathlib import Path

import pandas as pd

TEXT_DIR = Path("data/interim/text")
OUT = Path("data/interim/es_sections.jsonl")

# "Recomendaciones:" o una línea que solo dice "Recomendaciones" / "Recomendaciones de seguridad" / "Propuesta de
# recomendaciones" dentro de otra sección (típico del RESUMEN, que acaba con la tabla de recomendaciones)
INLINE_RECOMMENDATIONS = re.compile(
    r"^\s*((propuesta de )?recomendaci[oó]n(es)?( de seguridad| finales)?|recommendations?)\s*(:|$)", re.I)
HEADING = re.compile(r"^\s*(\d{1,2})((?:\.\d{1,2})*)(\.?\s*-?)\s*(\S.{2,95})$")

# Orden importante: la primera regla que encaja gana.
# "ANÁLISIS DE LAS CONCLUSIONES..." es análisis aunque contenga "CONCLUSIONES".
RULES = [
    ("recomendaciones", r"RECOMENDACI|RECOMMENDATION|COMENTARIOS Y SUGERENCIAS"),
    ("analisis", r"^AN[ÁA]LISIS|^ANALYSIS"),
    ("causas", r"CONCLUSI|CAUSA|CAUSE|FACTOR(ES)? SIST|SYSTEMIC"),
    ("resumen", r"RESUMEN|SUMMARY|S[ÍI]NTESIS"),
    ("analisis", r"INVESTIGACI|INVESTIGATION|COMPROBACI|CONSIDERACI|INDAGACI|AN[ÁA]LISIS|ANALYSIS|DELIBERA"),
    ("hechos", r"ANTECEDENTES|HECHOS|UBICACI|LOCALIZACI|LUGAR|PERSONAS|DA[ÑN]OS|MEDIDAS|PERTURBACI|"
               r"DESCRIPCI|RECOGIDA|DATOS|FACTS|SEQUENCE|SUCESO|CIRCUNSTANCIAS|MEASURES"),
]


def classify(title: str) -> str | None:
    upper = title.upper()
    for section, pattern in RULES:
        if re.search(pattern, upper):
            return section
    return None


def is_heading(line: str) -> tuple[bool, bool, str]:
    """(es encabezado, es de primer nivel, título)."""
    m = HEADING.match(line)
    if not m:
        return False, False, ""
    title = m.group(4).strip()
    letters = re.sub(r"[^A-Za-zÁÉÍÓÚÑáéíóúñ]", "", title)
    all_caps = len(letters) >= 4 and letters.upper() == letters
    # En minúsculas solo se acepta un título corto, con "." o "-" tras el número y con palabra clave:
    # así se descartan líneas de texto cortadas que empiezan por número ("07 la Dirección General...")
    titled = re.search(r"[.-]", m.group(3)) and len(title) <= 60 and title[0].isupper() and classify(title)
    if not (all_caps or titled):
        return False, False, ""
    top_level = m.group(2) == ""
    return True, top_level, title


def segment(text: str) -> tuple[dict[str, str], list[str]]:
    sections: dict[str, list[str]] = {}
    current = "preambulo"
    headings = []
    for line in text.split("\n"):
        heading, top_level, title = is_heading(line)
        if heading and top_level:
            current = classify(title) or "otros"
            headings.append(f"{title} -> {current}")
        elif INLINE_RECOMMENDATIONS.match(line):
            # Desde ~2010 el RESUMEN incluye la lista de recomendaciones ("Recomendaciones:"): es la etiqueta,
            # así que se manda a recomendaciones hasta el siguiente encabezado de primer nivel
            current = "recomendaciones"
            headings.append(f"{line.strip()} (dentro de otra sección) -> recomendaciones")
        sections.setdefault(current, []).append(line)
    return {k: "\n".join(v) for k, v in sections.items()}, headings


def main() -> None:
    rows = []
    for path in sorted(TEXT_DIR.glob("*.txt")):
        sections, headings = segment(path.read_text())
        rows.append({"file": path.stem, "headings": headings, **{f"sec_{k}": v for k, v in sections.items()}})

    with open(OUT, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    df = pd.DataFrame(rows)
    sec_cols = [c for c in df.columns if c.startswith("sec_")]
    print("Informes con cada sección (y nº medio de palabras):")
    for c in sec_cols:
        present = df[c].notna()
        words = df.loc[present, c].str.split().str.len().mean()
        print(f"  {c:22s} {present.sum():4d} / {len(df)}   {words:7.0f} palabras")
    print(f"Segmentación: {OUT}")


if __name__ == "__main__":
    main()
