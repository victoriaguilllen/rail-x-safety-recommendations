from src.web.audit_reasons import audit_reasons, justified_categories
from src.web.export_reports import place_keys


def test_medida_en_marcha_justifica_pasos_a_nivel():
    sec = ("Recomendaciones: dado que existe un paso superior de peatones y la supresión del paso a nivel para "
           "vehículos está en marcha, no se establecen recomendaciones específicas para este accidente. "
           "Madrid, 30 de septiembre de 2008. RESOLUCIÓN SOBRE LA INVESTIGACIÓN DEL ACCIDENTE")
    a = audit_reasons(sec, has_recommendations=False)
    assert {m["tipo"] for m in a["motivos"]} == {"medida_en_marcha", "proteccion_existente"}
    assert justified_categories(a, False) == ["C7"]


def test_sin_motivo_no_justifica():
    a = audit_reasons("Destinatario Número Recomendación No se establecen recomendaciones.", has_recommendations=False)
    assert [m["tipo"] for m in a["motivos"]] == ["sin_motivo"]
    assert justified_categories(a, False) == []


def test_motivo_en_la_frase_anterior():
    sec = ("El núcleo ferroviario se encuentra afectado por la ejecución de las obras de la nueva variante, que eliminará "
           "los pasos a nivel existentes. Es por ello, por lo que no se estima la realización de recomendaciones.")
    assert justified_categories(audit_reasons(sec, False), False) == ["C7"]


def test_propuesta_sin_registrar():
    sec = "Se estima conveniente recomendar que la Dirección General agilizara los trámites de la obra."
    assert audit_reasons(sec, has_recommendations=False)["propuesta_sin_registrar"]
    assert not audit_reasons(sec, has_recommendations=True)["propuesta_sin_registrar"]


def test_mismo_lugar():
    assert place_keys("Estación de Salou (Tarragona), PK 263,600") == {"salou"}
    assert place_keys("Línea Madrid - Hendaya, PK 285,330") == set()
    assert place_keys("Entre Neda y Ferrol (La Coruña), línea Betanzos-Infesta - Ferrol, PK 37,600") == {"neda", "ferrol"}
