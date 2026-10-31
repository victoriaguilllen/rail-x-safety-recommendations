"""Descarga los informes finales de la CIAF y la base de datos ERAIL desde la web de la ERA.

Fuentes (European Union Agency for Railways):
- Base de datos ERAIL exportada a Excel (investigaciones + recomendaciones de seguridad),
  enlazada desde https://www.era.europa.eu/era-folder/accident-investigation
- PDFs de los informes finales, organizados por país y año en
  https://www.era.europa.eu/era-folder/es-investigations

Uso:
    python -m src.data.download_ciaf                # España
    python -m src.data.download_ciaf --country uk   # otro país (p. ej. RAIB)
    python -m src.data.download_ciaf --only-manifest

Salida:
    data/raw/era/erail_database.xlsx
    data/raw/<pais>/pdf/*.pdf
    data/raw/<pais>/manifest.csv   (carpeta del año, nombre, URL, ruta local, tamaño, sha256)
"""

import argparse
import hashlib
import re
import time
from pathlib import Path
from urllib.parse import unquote, urljoin

import pandas as pd
import requests
from tqdm import tqdm

BASE = "https://www.era.europa.eu"
RAW = Path("data/raw")
HEADERS = {"User-Agent": "RAIL-X academic project (Universidad Pontificia Comillas)"}
DELAY = 5.0  # segundos entre peticiones; con 1 s la ERA responde 429 tras ~100 peticiones


def get(url: str, retries: int = 5) -> requests.Response:
    """GET con pausa entre peticiones; si el servidor responde 429 (demasiadas peticiones), espera y reintenta."""
    for attempt in range(retries):
        resp = requests.get(url, headers=HEADERS, timeout=120)
        if resp.status_code != 429:
            break
        # La ERA envía a veces "Retry-After: 0.000", así que se espera al menos 30 s, creciendo en cada intento
        wait = max(float(resp.headers.get("Retry-After", 0)), 30 * (attempt + 1))
        print(f"429 en {url}: esperando {wait} s")
        time.sleep(wait)
    resp.raise_for_status()
    time.sleep(DELAY)
    return resp


def links_in_main(html: str) -> list[str]:
    """Enlaces dentro del <main> de una página de carpeta de la ERA."""
    main = re.search(r"<main.*?</main>", html, re.S)
    html = main.group(0) if main else html
    return re.findall(r'href="([^"]+)"', html)


def download_erail_database() -> Path:
    """Descarga el Excel de ERAIL; su nombre lleva la fecha, así que se busca en la página."""
    page = get(f"{BASE}/era-folder/accident-investigation").text
    xlsx = [l for l in links_in_main(page) if l.lower().endswith(".xlsx") and "erail" in l.lower()]
    if not xlsx:
        raise RuntimeError("No se ha encontrado el Excel de ERAIL en la página de la ERA")
    url = urljoin(BASE, xlsx[0])
    out = RAW / "era" / "erail_database.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(get(url).content)
    (RAW / "era" / "erail_database_source.txt").write_text(url + "\n")
    print(f"ERAIL: {unquote(url)} -> {out}")
    return out


def build_manifest(country: str) -> pd.DataFrame:
    """Recorre la carpeta del país y sus subcarpetas anuales y lista todos los PDFs."""
    country_page = get(f"{BASE}/era-folder/{country}-investigations").text
    year_folders = [l for l in links_in_main(country_page) if re.fullmatch(r"/era-folder/\d{4}(-\d+)?", l)]

    rows = []
    for folder in tqdm(year_folders, desc="Carpetas anuales"):
        year = folder.split("/")[-1].split("-")[0]
        for link in links_in_main(get(BASE + folder).text):
            if link.lower().split("?")[0].endswith(".pdf"):
                url = urljoin(BASE, link.split("?")[0])
                rows.append({"folder_year": int(year), "filename": unquote(url.split("/")[-1]), "url": url})
    return pd.DataFrame(rows).drop_duplicates("url").reset_index(drop=True)


def download_pdfs(manifest: pd.DataFrame, country: str) -> pd.DataFrame:
    pdf_dir = RAW / country / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    paths, sizes, hashes = [], [], []
    for row in tqdm(manifest.itertuples(), total=len(manifest), desc="PDFs"):
        # Se antepone el año de la carpeta para evitar colisiones de nombres entre años
        path = pdf_dir / f"{row.folder_year}__{row.filename.strip()}"
        if not path.exists():
            try:
                path.write_bytes(get(row.url).content)
            except requests.RequestException as e:
                print(f"Error en {row.url}: {e}")
                paths.append(None), sizes.append(None), hashes.append(None)
                continue
        data = path.read_bytes()
        paths.append(str(path))
        sizes.append(len(data))
        hashes.append(hashlib.sha256(data).hexdigest())
    return manifest.assign(local_path=paths, size_bytes=sizes, sha256=hashes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", default="es", help="Código de carpeta de la ERA: es, uk, fr...")
    parser.add_argument("--only-manifest", action="store_true", help="Listar PDFs sin descargarlos")
    parser.add_argument("--skip-erail", action="store_true", help="No volver a descargar el Excel de ERAIL")
    parser.add_argument("--delay", type=float, default=DELAY, help="Segundos entre peticiones")
    args = parser.parse_args()
    globals()["DELAY"] = args.delay

    if not args.skip_erail:
        download_erail_database()

    manifest = build_manifest(args.country)
    print(f"{len(manifest)} PDFs encontrados para '{args.country}'")
    if not args.only_manifest:
        manifest = download_pdfs(manifest, args.country)

    out = RAW / args.country / "manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    print(f"Manifiesto: {out}")


if __name__ == "__main__":
    main()
