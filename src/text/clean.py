"""Quita de la entrada del modelo lo que delata las recomendaciones (son la etiqueta).

La segmentación (src/data/segment.py) ya deja fuera la sección de recomendaciones y la lista del resumen,
pero algunos informes las repiten en otros sitios (detectado al revisar los textos que leía el LLM):

1. Referencias cruzadas junto a cada causa: "[VER RECOMENDACIÓN Nº 1]", "Ver Recomendación 64/2024-1,
   Recomendación 64/2024-2 y ...", "See Recommendation no. 34/2020-4", "[SEE RECOMMENDATION No. 2]".
   Dicen cuántas recomendaciones hay y qué causa lleva recomendación.
2. Bloques que resumen o copian las recomendaciones dentro del resumen, las conclusiones o el apéndice
   en inglés: "7 Recomendaciones / Se establecen 2 recomendaciones ...", "Se establecen las siguientes
   Recomendaciones ...", "Six safety recommendations (via NSA) are proposed ...", "SAFETY RECOMMENDATIONS
   / Addressee / ...". Se corta desde el inicio del bloque hasta el siguiente encabezado numerado en
   mayúsculas o el final del texto. Los pies de página ("Comisión de Investigación...") no cierran el
   bloque, porque la lista suele seguir en la página siguiente (fallo detectado en ES-10647 y ES-10699).

3. Frases que dicen que no hay recomendaciones ("no se establecen recomendaciones") o paréntesis
   "(recomendaciones nos 3 y 4)", frases sobre "la recomendación ... que se propone en este informe",
   cabeceras sueltas de la tabla ("Destinatario / Implementador final / Número") y números de
   recomendación sueltos ("11/2023-6").

Las menciones genéricas ("formulando recomendaciones de seguridad", "safety recommendations" del
preámbulo legal) y las que citan recomendaciones de OTROS informes o normas ("las recomendaciones de la
CIAF del suceso de Socuéllamos", "Recomendación técnica 2/2014") se dejan: no dicen nada del informe concreto.
"""

import re

_ID = r"(?:n[ºo°]\.?\s*)?\d+(?:/\d+)?(?:\s*[-–]\s*\d+)?(?![\wªº])"  # "5ª" es un ordinal de otro documento
_REC = r"(?:recomendaci[oó]n(?:es)?(?:\s+de\s+seguridad)?|(?:safety\s+)?recommendations?)"
# "Ver Recomendación 64/2024-1, Recomendación 64/2024-2 y Recomendación 64/2024-7", con o sin corchetes
CROSS_REF = re.compile(
    rf"\[?\s*(?:\b(?:ver|v[eé]ase|see)\s+(?:la\s+|las\s+)?)?{_REC}\s+{_ID}"
    rf"(?:\s*(?:,|\by\b|\band\b|&)\s*(?:{_REC}\s+)?{_ID})*\s*\]?",
    re.IGNORECASE)
# corchetes que quedan solo con la referencia ("[VER RECOMENDACIÓN]" sin número)
BRACKET_REF = re.compile(rf"\[\s*(?:ver|see)\s+{_REC}[^\]]*\]", re.IGNORECASE)
# "(recomendaciones nos 3 y 4)"
PAREN_REF = re.compile(rf"\(\s*{_REC}\s+n[ºo°]?s?\.?\s*\d[^)]*\)", re.IGNORECASE)
# "la Recomendación de seguridad nº 38/2017-1, que se propone en este informe, se basa en ...": la frase entera
THIS_REPORT = re.compile(
    r"[^.\n]*recom+endaci[^.\n]*\b(?:se\s+propone|propuesta|se\s+formula|se\s+emite|se\s+establece)[^.\n]*\ben\s+este\s+informe[^.\n]*\.?"
    r"|[^.\n]*recommendation[^.\n]*\b(?:proposed|issued|made)\s+in\s+this\s+report[^.\n]*\.?",
    re.IGNORECASE)
# "no se establecen recomendaciones": delata que el informe no tiene ninguna (todas las etiquetas a 0)
NONE_SENT = re.compile(
    r"[^.\n]*\bno\s+se\s+(?:establecen|establecieron|estiman|emiten|formulan|proponen)\s+recomendaciones[^.\n]*\.?",
    re.IGNORECASE)

BLOCK_START = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(?:recomendaciones(?:\s+de\s+seguridad)?|(?:saf+ety\s+)?recom+endations)\s*:?\s*$"
    r"|^.*\bse\s+(?:establecen|emiten|formulan|proponen)\s+(?:las\s+siguientes|\d+|\w+)\s+recomendaciones"
    r"|^.*\b(?:\w+\s+)?(?:safety\s+)?recommendations\b.*\b(?:are|were)\s+(?:proposed|issued|made|established)",
    re.IGNORECASE)
# fin del bloque: el siguiente encabezado numerado en mayúsculas, con o sin número de página delante
# ("53 CONCLUSIONS", "34 7. APPENDIX: ENGLISH SUMMARY", "9 3. DESCRIPCIÓN DEL SUCESO")
BLOCK_END = re.compile(r"^\s*(?:\d+\s+)?\d+(?:\.\d+)*\.?\s+[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ ,.:]{3,}$")
# los pies de página ("Comisión de Investigación...", "Informe Final 122/2024") NO cierran el bloque: la lista
# de recomendaciones suele seguir en la página siguiente. Solo se usan si no aparece un encabezado.
FOOTER = re.compile(r"^\s*(?:informe\s+(?:final|t[eé]cnico)\b|comisi[oó]n\s+de\s+investigaci[oó]n)", re.IGNORECASE)
MAX_BLOCK = 150  # líneas; un bloque más largo sin encabezado se corta en el primer pie de página
# cabeceras de la tabla de recomendaciones que quedan sueltas ("Destinatario / Implementador final / Número")
TABLE_HEADER = re.compile(
    r"^\s*(?:destinatario|implementador(?:\s+final)?|final|n[uú]mero|addressee|(?:final|end)\s+implementer|number"
    r"|recommendation\s+text|texto\s+de\s+la\s+recomendaci[oó]n)\s*$", re.IGNORECASE)
# número de recomendación suelto: expediente/año-n ("11/2023-6", "44/08-1")
REC_ID = re.compile(r"(?<![\d/])\d{1,3}/(?:20)?\d{2}\s*[-–]\s*\d{1,2}(?![\d/])")


def drop_blocks(text: str) -> str:
    lines = text.split("\n")
    keep = [True] * len(lines)
    i = 0
    while i < len(lines):
        if not BLOCK_START.match(lines[i]):
            i += 1
            continue
        j = next((k for k in range(i + 1, len(lines)) if BLOCK_END.match(lines[k])), len(lines))
        if j - i > MAX_BLOCK:
            j = next((k for k in range(i + 1, len(lines)) if FOOTER.match(lines[k])), j)
        for k in range(i, j):
            keep[k] = False
        i = j
    return "\n".join(l for l, k in zip(lines, keep) if k and not TABLE_HEADER.match(l))


def clean_recommendations(text: str) -> str:
    text = drop_blocks(text)
    text = BRACKET_REF.sub(" ", text)
    text = PAREN_REF.sub(" ", text)
    text = THIS_REPORT.sub(" ", text)
    text = NONE_SENT.sub(" ", text)
    text = CROSS_REF.sub(" ", text)
    text = REC_ID.sub(" ", text)
    return re.sub(r"\(\s*\)|\[\s*\]", " ", text)  # paréntesis que quedan vacíos
