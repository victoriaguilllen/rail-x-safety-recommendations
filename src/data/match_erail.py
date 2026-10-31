"""Enlaza cada PDF descargado de la ERA con su ficha en la base de datos ERAIL.

Reglas, por orden de fiabilidad:
1. id: el nombre del fichero contiene el identificador ERAIL (p. ej. "ES-2902").
2. date: se deduce la fecha del suceso del nombre del fichero y se busca una única
   investigación española con esa fecha. Formatos observados:
   - "ES dd.mm.aaaa ..."        fecha del suceso explícita
   - "IF-ddmmaa-ddmmaa-CIAF"    formato antiguo: suceso, publicación
   - "aammdd-aammdd-IF"         formato nuevo: publicación, suceso
   Si hay varias investigaciones el mismo día, el caso queda como "ambiguous".
3. Sin coincidencia: "unmatched" (se revisa a mano).

Uso:
    python -m src.data.match_erail

Salida:
    data/interim/es_corpus_index.csv  (una fila por PDF con su occurrence_id ERAIL y el método)
"""

import re
from datetime import date
from pathlib import Path

import pandas as pd

ERAIL = Path("data/raw/era/erail_database.xlsx")
MANIFEST = Path("data/raw/es/manifest.csv")
OUT = Path("data/interim/es_corpus_index.csv")
PDF_DIR = Path("data/raw/es/pdf")


def to_date(d: str, m: str, y: str) -> date | None:
    year = int(y) + 2000 if len(y) == 2 else int(y)
    try:
        return date(year, int(m), int(d))
    except ValueError:
        return None


def occurrence_date(filename: str, folder_year: int) -> date | None:
    """Fecha del suceso deducida del nombre del fichero, o None si no se reconoce."""
    explicit = re.match(r"ES[ _](\d{2})[. ](\d{2})[. ](\d{4})", filename)
    if explicit:
        return to_date(*explicit.groups())

    # Formato antiguo: IF-ddmmaa-[2-]ddmmaa (el "-2-" indica un segundo suceso del mismo día)
    old = re.search(r"(?:I[FD]|RS)[-_ ](\d{2})(\d{2})(\d{2})[-_]", filename)
    if old:
        return to_date(*old.groups())

    # 2022-2025: aaaa-nº-mmdd-IF
    numbered = re.search(r"(20\d{2})-\d{1,3}-(\d{2})(\d{2})-IF", filename, re.I)
    if numbered:
        y, m, d = numbered.groups()
        return to_date(d, m, y)

    # Formato nuevo: publicación-suceso-IF; el suceso aparece como aammdd o como ddmmaa,
    # así que se prueban ambos y se elige el que cae en el año de la carpeta de la ERA
    new = re.search(r"\d{6}[- ]?(\d{2})(\d{2})(\d{2})[- ]?IF", filename, re.I)
    if new:
        a, b, c = new.groups()
        for cand in (to_date(c, b, a), to_date(a, b, c)):
            if cand and cand.year == folder_year:
                return cand
    return None


def words(text: str) -> set[str]:
    """Palabras de 4 o más letras, en minúsculas y sin tildes, para comparar lugares."""
    text = text.lower().translate(str.maketrans("áéíóúàèòïüç", "aeiouaeoiuc"))
    return {w for w in re.findall(r"[a-zñ]{4,}", text) if w not in {"ciaf", "estacion", "between"}}


def best_by_location(filename: str, candidates: list[str], titles: dict[str, str]) -> str | None:
    """Entre varias investigaciones del mismo día, la única cuyo título comparte palabras con el fichero."""
    name_words = words(filename)
    hits = [c for c in candidates if name_words & words(titles[c])]
    return hits[0] if len(hits) == 1 else None


def main() -> None:
    inv = pd.read_excel(ERAIL, sheet_name="Investigations")
    es = inv[inv["Country"] == "Spain"].copy()
    es["occ_date"] = pd.to_datetime(es["Date of occurrence"], errors="coerce").dt.date
    ids = set(es["ERAIL Occurrence"])
    by_date = es.groupby("occ_date")["ERAIL Occurrence"].apply(list).to_dict()
    titles = (es["ERAIL Occurrence"] + " " + es["Title"].astype(str) + " " + es["Location name"].astype(str))
    titles = dict(zip(es["ERAIL Occurrence"], titles))

    manifest = pd.read_csv(MANIFEST)
    # Misma convención de nombres que download_ciaf.py; no depende de que el manifiesto esté actualizado
    manifest["local_path"] = [str(PDF_DIR / f"{y}__{f.strip()}") for y, f in zip(manifest["folder_year"], manifest["filename"])]
    rows = []
    for r in manifest.itertuples():
        found_id = re.search(r"ES-\d{2,}", r.filename, re.I)
        found_id = found_id.group(0).upper() if found_id else None
        occ = occurrence_date(r.filename, r.folder_year)
        candidates = by_date.get(occ, [])
        if found_id in ids:
            match, method = found_id, "id"
        elif len(candidates) == 1:
            match, method = candidates[0], "date"
        elif len(candidates) > 1 and best_by_location(r.filename, candidates, titles):
            match, method = best_by_location(r.filename, candidates, titles), "date+location"
        elif candidates:
            match, method = "|".join(candidates), "ambiguous"
        else:
            match, method = None, "unmatched"
        rows.append({**r._asdict(), "occ_date_from_name": occ, "occurrence_id": match, "match_method": method})

    out = pd.DataFrame(rows).drop(columns="Index")
    # Documentos que no son informes finales (p. ej. notas de avance o declaraciones intermedias)
    out["is_interim"] = out["filename"].str.contains("interim|avance", case=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print(out["match_method"].value_counts().to_string())
    matched = out[out["match_method"].isin(["id", "date", "date+location"])]
    print(f"\nInvestigaciones ERAIL distintas con PDF: {matched['occurrence_id'].nunique()} de {len(es)}")
    print(f"PDFs enlazados a la misma investigación: {matched['occurrence_id'].duplicated().sum()}")
    print(f"Índice: {OUT}")


if __name__ == "__main__":
    main()
