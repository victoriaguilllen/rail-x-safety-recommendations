from src.text.anonymize import anonymize, build_lexicon

CORPUS = [
    "El tren pasó por la estación de Toro. La estación tenía señal de entrada y el maquinista frenó.",
    "En la estación se estableció bloqueo telefónico supletorio (BTS) y el sistema ASFA actuó.",
    "La señal estaba en rojo. Señal de salida y vía general.",
]


def test_nombre_desconocido_se_anonimiza():
    lex = build_lexicon(CORPUS)
    out = anonymize("El tren llegó a Adamuz y la estación estaba vacía.", lex)
    assert "Adamuz" not in out and "NOMBRE" in out
    assert "estación" in out


def test_palabras_comunes_con_mayuscula_se_conservan():
    lex = build_lexicon(CORPUS)
    out = anonymize("La estación de Toro. Señal en rojo.", lex)
    assert out.startswith("La estación de NOMBRE")
    assert "Señal" in out


def test_siglas_tecnicas_se_conservan():
    lex = build_lexicon(CORPUS)
    out = anonymize("Actuó el ASFA durante el BTS.", lex)
    assert "ASFA" in out and "BTS" in out


def test_identificadores_y_pk():
    lex = build_lexicon(CORPUS)
    out = anonymize("El tren 25538 (UT470120) en el P.K. 68+042 a 160 km/h.", lex)
    assert "25538" not in out and "UT470120" not in out and "68+042" not in out
    assert "160 km/h" in out


def test_nombres_seguidos_se_unen():
    lex = build_lexicon(CORPUS)
    assert anonymize("El tren va a Medina Sidonia hoy.", lex) == "El tren va a NOMBRE hoy."


def test_alineada_coincide_y_recupera_nombres():
    from src.text.anonymize import anonymize_aligned
    lex = build_lexicon(CORPUS)
    text = "El tren 25538 llegó a Medina Sidonia y a Toro."
    anon, shown = anonymize_aligned(text, lex)
    assert anon == anonymize(text, lex).split()
    assert " ".join(shown) == text
