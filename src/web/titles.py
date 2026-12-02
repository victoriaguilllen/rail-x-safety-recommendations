"""Títulos de los informes en español para la web.

Los títulos vienen de la base de datos ERAIL de la ERA, que los guarda en inglés con el formato
"<tipo de suceso>, <fecha>, <lugar>". El texto de los PDF no sirve como título (casi todos empiezan con
"INFORME DEFINITIVO SOBRE LA INVESTIGACIÓN..."). El tipo de suceso se traduce con un diccionario cerrado (los 18 tipos de ERAIL)
y la fecha se normaliza a dd/mm/aaaa. El lugar es texto libre en inglés y no se traduce bien con reglas, así
que está traducido a mano en annotations/lugares_es.csv (revisable y versionado).
"""

import re
from pathlib import Path

import pandas as pd

EVENT_TYPES = {
    "accident to persons caused by rs in motion": "Arrollamiento de personas",
    "train derailment": "Descarrilamiento",
    "level crossing accident": "Accidente en paso a nivel",
    "spad": "Rebase de señal en parada",
    "trains collision": "Colisión entre trenes",
    "trains collision with an obstacle": "Colisión con un obstáculo",
    "operational event": "Suceso de explotación",
    "other event": "Otro suceso",
    "other": "Otro suceso",
    "runaway": "Escape de material",
    "fire in rs": "Incendio en material rodante",
    "wrong-side signalling failure": "Fallo de señalización del lado inseguro",
    "wrong-side signaling failure": "Fallo de señalización del lado inseguro",
    "unauthorised train movement other than spad": "Movimiento no autorizado de un tren",
    "broken wheels or axles": "Rotura de ruedas o ejes",
    "broken axles": "Rotura de ejes",
    "infrastructure events": "Suceso de infraestructura",
}

PLACES = Path("annotations/lugares_es.csv")
DATES = [
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), lambda m: (int(m[3]), int(m[2]), int(m[1]))),
    (re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b"), lambda m: (int(m[1]), int(m[2]), int(m[3]))),
]


def _date(text: str) -> str:
    for pattern, parts in DATES:
        m = pattern.search(text)
        if m:
            a, b, y = parts(m)
            y = y + 2000 if y < 100 else y
            d, mo = (b, a) if a <= 12 < b else (a, b)   # ERAIL mezcla dd/mm y mm/dd
            return f"{d:02d}/{mo:02d}/{y}"
    return ""


def load_places() -> dict[str, str]:
    return pd.read_csv(PLACES).set_index("occurrence_id")["lugar"].to_dict() if PLACES.exists() else {}


def spanish_title(title: str, place: str | None = None) -> str:
    """'Train derailment, 26/11/2023, Atocha (Madrid)' -> 'Descarrilamiento · 26/11/2023 · Atocha (Madrid)'."""
    title = str(title).strip()
    event, _, rest = title.partition(",")
    event = EVENT_TYPES.get(event.strip().lower(), event.strip())
    return " · ".join(x for x in [event, _date(rest), place] if x)
