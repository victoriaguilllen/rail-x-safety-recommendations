"""Capa de auditoría: por qué un informe NO emite una recomendación (no forma parte del modelo).

El modelo nunca lee la sección de recomendaciones: es lo que tiene que adivinar, y dársela sería una fuga.
Pero cuando el texto respalda una categoría que no se recomendó (un posible hueco), el motivo suele estar
precisamente en esa sección: "dado que la supresión del paso a nivel está en marcha, no se establecen
recomendaciones". Este módulo lee la sección con reglas explícitas y revisables:

- extrae las frases que explican por qué no se recomienda y las clasifica por tipo de motivo;
- detecta las categorías a las que se refiere cada motivo (por palabras clave del tema);
- detecta propuestas de recomendación en la sección de informes que no tienen ninguna recomendación
  registrada en la base de datos europea (posible error de etiqueta).

Las reglas son deliberadamente simples para que cualquiera pueda comprobar por qué una alerta se marca como
justificada. Trabajo futuro: clasificar los motivos con un LLM validado con una muestra manual.
"""

import re
import unicodedata

NEGATION = re.compile(
    r"no se (?:establecen|establece|emiten|emite|formulan|formula|proponen|propone|realizan|considera|consideran|estima|estiman)"
    r"[^.]{0,80}?recomendaci|no (?:procede|resulta necesario|es necesario|se considera necesario)[^.]{0,60}?recomend"
    r"|ninguna recomendaci|sin recomendaciones", re.I)
REASONS = [
    ("medida_en_marcha", "Medida ya prevista o en marcha",
     r"en marcha|prevista|previsto|se ha procedido|en ejecuci[oó]n|ejecuci[oó]n de las obras|obras de|proyecto de construcci"
     r"|licitaci[oó]n|actualmente|eliminar[aá]|se est[aá] (?:llevando|ejecutando|realizando)|est[aá] programad"),
    ("proteccion_existente", "Ya existe una protección o alternativa",
     r"existe un paso|existen? (?:una )?pasarela|zona vallada|vallad[oa]|paso (?:superior|inferior)|pasarela|ya dispone|ya existe"),
    ("circunstancias", "Circunstancias del suceso o conducta de terceros",
     r"circunstancias en que se produjo|imprudencia|conducta (?:de|del)|voluntari|intencionad|suicid|ajen[oa]s? al sistema ferroviario"),
    ("competencia", "Competencia de otro organismo",
     r"competencia de|corresponde a (?:la|el|otro|otra)|fuera del [aá]mbito|no es competencia"),
    ("ya_recomendado", "Ya recomendado antes",
     r"ya (?:se )?(?:ha|han) (?:formulado|emitido|establecido|realizado)|se remite a (?:la|las) recomendaci|recomendaciones? (?:anteriores|previas|ya)"),
]
PROPOSAL = re.compile(r"se recomienda|recomendar que|recomendable que|se estima conveniente recomendar|se propone que|se insta", re.I)
TOPICS = {
    "C1": r"\bv[ií]a\b|carril|traviesa|desv[ií]o|talud|drenaje|infraestructura|catenaria",
    "C2": r"se[ñn]al|enclavamiento|asfa|etcs|baliza|bloqueo",
    "C3": r"material rodante|\bfrenos?\b|\bruedas?\b|\bejes?\b|mantenimiento del material|locomotora|vag[oó]n",
    "C4": r"formaci[oó]n|habilitaci[oó]n|reciclaje|\bpersonal\b",
    "C5": r"procedimiento|reglamento|consigna|norma|comunicaci[oó]n",
    "C6": r"gesti[oó]n de la seguridad|sgs|evaluaci[oó]n de riesgos|supervisi[oó]n",
    "C7": r"pasos? a nivel|pasos? inferior|pasos? superior|pasarela|peat[oó]n|peatonal|vallad|intrus|carretero",
}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return re.sub(r"\W+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip()


CONNECTOR = re.compile(r"^(?:es por ello|por ello|por este motivo|por esta raz[oó]n|por tanto|por lo tanto|en consecuencia)", re.I)
END = re.compile(r"RESOLUCI[OÓ]N SOBRE LA INVESTIGACI[OÓ]N|\bMadrid,? (?:a )?\d{1,2} de \w+ de \d{4}|COMENTARIOS? Y SUGERENCIAS", re.I)


def sentences(section: str) -> list[str]:
    text = re.sub(r"\s+", " ", section or "")
    # la resolución del Pleno y la firma repiten la sección; se corta antes
    end = END.search(text)
    text = text[:end.start()] if end else text
    text = re.sub(r"\b(?:Destinatario|N[uú]mero|Recomendaci[oó]n)\b\s*", "", text)   # cabeceras de la tabla
    parts = re.split(r"(?<=[.;])\s+(?=[A-ZÁÉÍÓÚÑ0-9])|\s(?=\d+\.\s+RECOMENDACIONES)", text)
    out, seen = [], set()
    for p in parts:
        p = re.sub(r"^(?:\d+\.\s*)?RECOMENDACIONES\s*[:.-]?\s*|^Recomendaciones:\s*", "", p.strip()).strip(" -")
        key = _norm(p)[:120]
        if len(p.split()) >= 4 and key not in seen:
            seen.add(key)
            out.append(p)
    return out


def audit_reasons(section: str | None, has_recommendations: bool) -> dict:
    """Motivos para no recomendar en la sección de recomendaciones de un informe."""
    found = []
    sents = sentences(section or "")
    for j, s in enumerate(sents):
        if not NEGATION.search(s):
            continue
        if CONNECTOR.search(s) and j > 0:   # "Es por ello, por lo que no se..." -> el motivo está en la frase anterior
            s = f"{sents[j - 1]} {s}"
        kinds = [(k, label) for k, label, pat in REASONS if re.search(pat, s, re.I)] or [("sin_motivo", "Sin motivo explícito")]
        cats = [c for c, pat in TOPICS.items() if re.search(pat, s, re.I)]
        for k, label in kinds:
            found.append({"tipo": k, "etiqueta": label, "texto": s[:400], "cats": cats})
    proposal = (not has_recommendations) and any(PROPOSAL.search(s) and not NEGATION.search(s) for s in sentences(section or ""))
    # un motivo concreto hace redundante el "sin motivo" de otra frase del mismo informe
    if any(f["tipo"] != "sin_motivo" for f in found):
        found = [f for f in found if f["tipo"] != "sin_motivo"]
    uniq, seen = [], set()
    for f in found:
        key = (f["tipo"], _norm(f["texto"])[:80])
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return {"motivos": uniq, "propuesta_sin_registrar": proposal}


def justified_categories(reasons: dict, has_recommendations: bool) -> list[str]:
    """Categorías cuya ausencia queda justificada por el propio informe.

    Un motivo concreto justifica las categorías de las que habla. Si el informe no emite ninguna recomendación
    y da un motivo concreto que no nombra ningún tema, el motivo vale para todo el informe.
    """
    cats = set()
    for m in reasons["motivos"]:
        if m["tipo"] == "sin_motivo":
            continue
        if m["cats"]:
            cats |= set(m["cats"])
        elif not has_recommendations:
            cats |= {f"C{i}" for i in range(1, 8)}
    return sorted(cats)
