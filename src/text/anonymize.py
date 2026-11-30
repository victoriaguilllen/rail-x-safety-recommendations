"""Anonimización de nombres propios e identificadores para que el modelo no memorice casos concretos.

Motivo (XAI global, docs/texto_resultados.md): con pesos de recencia, las palabras con más IG del modelo
principal en C2, C4, C5 y C6 eran nombres de casos (estaciones como Toro o Tardienta, trenes como 25538,
empresas). El modelo aprendía *qué accidentes* tenían una categoría, no *qué hallazgos* llevan a ella.
La lista fija de topónimos de mask_shortcuts.py no cubre estaciones pequeñas, así que aquí los nombres se
detectan con el propio corpus, sin listas:

- Un nombre propio es una palabra con mayúscula inicial cuya forma en minúscula no es habitual en los
  informes de entrenamiento: "Toro" no aparece nunca como "toro"; "Estación" aparece a menudo como
  "estación", así que se conserva. Regla: en el léxico entran las palabras que salen en minúscula en al menos
  el MAX_LOWER de sus apariciones (build_lexicon).
- Las siglas en mayúsculas (ASFA, CTC, BTS, ETCS) se conservan: son sobre todo términos técnicos y no se
  pueden distinguir de un nombre escrito en mayúsculas en un título (límite conocido).
- Identificadores con dígitos: mezcla de letras y números (UT470120, E'7, S1) o números de 4+ cifras (trenes,
  años, PK sin separador) pasan a NUM. Los números cortos (160 km/h, 15 mm) se conservan: son contenido.

Los nombres se sustituyen por NOMBRE (varios seguidos, por uno solo). Se conserva el resto del texto tal cual
(mayúsculas y tildes), a diferencia de mask_shortcuts.mask, que pasaba todo a minúsculas.
"""

import re
from collections import Counter

MAX_LOWER = 0.2
# palabras con mayúscula que no son nombres de casos: se conservan aunque casi nunca salgan en minúscula
KEEP = {"Reglamento", "General", "Circulación", "Ley", "Real", "Decreto", "Orden", "Ministerio", "Fomento",
        "Seguridad", "Ferroviaria", "Comisión", "Investigación", "Accidentes", "Ferroviarios", "Directiva",
        "Anexo", "Apartado", "Artículo", "Tabla", "Figura", "Foto", "Fotografía", "Croquis", "Plano"}
WORD = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÈÒÇàèòçÏï·]+")
ID = re.compile(r"\b\d+\+\d+\b|\b(?=[\w'’/.-]*\d)(?=[\w'’/.-]*[A-Za-z])[\w'’/.-]+|\b\d{4,}\b")


def build_lexicon(texts) -> set[str]:
    """Palabras que en el corpus aparecen en minúscula con frecuencia (>= MAX_LOWER de sus apariciones).

    Se construye solo con los informes de entrenamiento. Una palabra con mayúscula inicial cuya forma en
    minúscula no está en el léxico se trata como nombre propio, también en informes nuevos: un topónimo que
    el modelo no ha visto nunca no está en el léxico y se anonimiza.
    """
    lower, title = Counter(), Counter()
    for t in texts:
        for w in WORD.findall(t):
            if w.islower():
                lower[w] += 1
            elif w[0].isupper() and (len(w) == 1 or w[1:].islower()):
                title[w.lower()] += 1
    return {w for w, n in lower.items() if n / (n + title[w]) >= MAX_LOWER}


def is_name(word: str, lexicon: set[str]) -> bool:
    if len(word) < 3 or word in KEEP:
        return False
    if word[0].isupper() and word[1:].islower():
        return word.lower() not in lexicon
    return False


def anonymize(text: str, lexicon: set[str]) -> str:
    text = ID.sub("NUM", text)

    def repl(m: re.Match) -> str:
        w = m.group(0)
        return "NOMBRE" if is_name(w, lexicon) else w

    text = WORD.sub(repl, text)
    return re.sub(r"NOMBRE(?:[ \t-]+NOMBRE)+", "NOMBRE", text)
