from src.web.titles import load_places, spanish_title


def test_tipo_y_fecha_en_espanol():
    t = spanish_title("Train derailment, 26/11/2023, Atocha (Madrid)", "Atocha (Madrid)")
    assert t == "Descarrilamiento · 26/11/2023 · Atocha (Madrid)"


def test_fechas_en_otros_formatos():
    assert "05/04/2007" in spanish_title("Level crossing accident, 2007-04-05, La Garriga station")
    assert "30/04/2007" in spanish_title("Accident to persons caused by RS in motion, 4/30/2007, X")


def test_todos_los_lugares_traducidos():
    places = load_places()
    assert len(places) >= 299 and not any("station" in p or "between" in p.lower() for p in places.values())
