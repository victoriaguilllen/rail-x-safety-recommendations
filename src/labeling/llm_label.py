"""Etiquetado asistido por LLM de las recomendaciones de seguridad (sección 4.3, paso 3).

Usa la misma guía que la anotación manual (annotations/guia_etiquetado.md) como prompt de sistema.
La respuesta se fuerza a un esquema JSON (categoría principal, secundaria opcional y justificación).

Requisitos: credenciales de la API de Anthropic (variable ANTHROPIC_API_KEY, p. ej. en un fichero .env
que NO se sube al repositorio, o `ant auth login`).

Uso:
    python -m src.labeling.llm_label --input data/processed/to_annotate.csv   # muestra manual (para el kappa)
    python -m src.labeling.llm_label --all                                     # todas las recomendaciones
    python -m src.labeling.llm_label --all --limit 5                           # prueba con 5

Es reanudable: las recomendaciones ya etiquetadas en el fichero de salida se saltan.

Salida:
    data/processed/labels_recs_llm.csv
"""

import argparse
import json
from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from src.labeling.make_sample import load_spanish_recommendations

GUIDE = Path("annotations/guia_etiquetado.md")
OUT = Path("data/processed/labels_recs_llm.csv")
MODEL = "claude-opus-5-5"
CATEGORIES = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "NINGUNA"]

SCHEMA = {
    "type": "object",
    "properties": {
        "label_main": {"type": "string", "enum": CATEGORIES},
        "label_secondary": {"type": "string", "enum": CATEGORIES + ["-"]},
        "justification": {"type": "string"},
    },
    "required": ["label_main", "label_secondary", "justification"],
    "additionalProperties": False,
}

INSTRUCTIONS = """Eres un anotador experto en seguridad ferroviaria. Etiqueta recomendaciones de seguridad \
de la CIAF siguiendo estrictamente la guía de etiquetado de abajo.

Para cada recomendación devuelve:
- label_main: la categoría principal (C1-C7 o NINGUNA).
- label_secondary: una segunda categoría solo si es claramente necesaria según la guía; si no, "-".
- justification: una frase breve en español citando la regla de la guía que aplicas.

<guia_etiquetado>
{guide}
</guia_etiquetado>"""


def label_one(client: anthropic.Anthropic, system: list, rec_id: str, text: str) -> dict:
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": f"Recomendación {rec_id}:\n{text}"}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        # Si los filtros de seguridad rechazaran la petición, se reintenta con el modelo alternativo recomendado
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return {"label_main": None, "label_secondary": None, "justification": "REFUSAL"}
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    data["model"] = response.model
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="CSV con columnas rec_id y text (p. ej. to_annotate.csv)")
    group.add_argument("--all", action="store_true", help="Todas las recomendaciones españolas de ERAIL")
    parser.add_argument("--limit", type=int, help="Etiquetar solo las primeras N (para probar)")
    args = parser.parse_args()

    load_dotenv()
    client = anthropic.Anthropic()
    # La guía es idéntica en todas las peticiones: se cachea para no pagarla entera cada vez
    system = [{"type": "text", "text": INSTRUCTIONS.format(guide=GUIDE.read_text()),
               "cache_control": {"type": "ephemeral", "ttl": "1h"}}]

    recs = pd.read_csv(args.input) if args.input else load_spanish_recommendations()
    done = set(pd.read_csv(OUT)["rec_id"]) if OUT.exists() else set()
    todo = recs[~recs["rec_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for row in tqdm(todo.itertuples(), total=len(todo), desc="Etiquetando"):
        try:
            result = label_one(client, system, row.rec_id, row.text)
        except anthropic.APIStatusError as e:
            print(f"Error en {row.rec_id}: {e.status_code} {e.message}")
            continue
        record = {"rec_id": row.rec_id, "occurrence_id": row.occurrence_id, **result, "source": "llm"}
        # Se escribe fila a fila para poder reanudar si se interrumpe
        pd.DataFrame([record]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)

    print(f"Etiquetas: {OUT}")


if __name__ == "__main__":
    main()
