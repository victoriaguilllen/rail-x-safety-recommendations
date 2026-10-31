"""Descarga los microdatos de accidentes de la FRA (Form 54) desde data.transportation.gov.

Fuente: Federal Railroad Administration, "Rail Equipment Accident/Incident Data (Form 54)",
https://data.transportation.gov/d/85tf-25kj (dominio público, gobierno de EE. UU.).

Uso:
    python -m src.data.download_fra          # CSV legible + diccionario
    python -m src.data.download_fra --raw    # además, el CSV con valores crudos

Salida en data/raw/fra/.
"""

import argparse
from pathlib import Path

import requests

OUT = Path("data/raw/fra")
FILES = {
    "form54.csv": "https://data.transportation.gov/api/views/85tf-25kj/rows.csv?accessType=DOWNLOAD",
    "Form54_Data_Dictionary.xlsx": (
        "https://data.transportation.gov/api/views/85tf-25kj/files/"
        "59396d62-a569-4fc2-883a-6dbcdb368c07?download=true&filename=Form54_Data_Dictionary.xlsx"
    ),
}
RAW_FILE = {"form54_raw.csv": "https://data.transportation.gov/api/views/aqxq-n5hy/rows.csv?accessType=DOWNLOAD"}


def download(name: str, url: str) -> None:
    path = OUT / name
    if path.exists():
        print(f"Ya existe: {path}")
        return
    print(f"Descargando {name}...")
    with requests.get(url, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with open(path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    print(f"  {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="Descargar también el CSV con valores crudos")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    files = FILES | (RAW_FILE if args.raw else {})
    for name, url in files.items():
        download(name, url)


if __name__ == "__main__":
    main()
