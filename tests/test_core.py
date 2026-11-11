"""Tests rápidos de las piezas del pipeline. Ejecutar con: python -m pytest -q

Los tests marcados `datos` solo corren si existen los datos derivados (data/processed, models); el resto
usa entradas sintéticas y no necesita descargas.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.extract_text import clean_pages
from src.data.segment import segment
from src.labeling.agreement import CATEGORIES
from src.text.mask_shortcuts import mask
from src.text.train_baseline import metrics
from src.text.train_embeddings import chunk, doc_vectors
from src.xai.consistency import manual_lexicon, term_domains
from src.xai.text_insights import PREVIOUS_REF, REITERATION, split_recommendations

DATA = Path("data/processed/text_dataset.parquet")
SECTIONS = Path("data/interim/es_sections.jsonl")
datos = pytest.mark.skipif(not DATA.exists() or not SECTIONS.exists(), reason="faltan datos derivados")


# --- Extracción y segmentación ----------------------------------------------------------------
def test_clean_pages_quita_cabeceras_repetidas_y_numeros_de_pagina():
    content = ["El tren circulaba por la vía 1", "Se detectó una rotura de carril", "La señal estaba en rojo"]
    pages = [f"CIAF Informe final\n{c}\nPágina {i} de 3" for i, c in enumerate(content, 1)]
    out = clean_pages(pages)
    assert "CIAF Informe final" not in out
    assert "Página" not in out
    assert all(c in out for c in content)


def test_clean_pages_conserva_encabezados_numerados_partidos():
    # "1." en su propia línea en todas las páginas no debe borrarse como si fuera una cabecera repetida
    pages = ["1.\nRESUMEN\nuno", "2.\nHECHOS\ndos", "3.\nANÁLISIS\ntres"]
    out = clean_pages(pages)
    assert "1. RESUMEN" in out and "3. ANÁLISIS" in out


def test_segment_separa_secciones_principales():
    text = "1. RESUMEN\nresumen breve\n2. HECHOS\nlo que pasó\n3. ANÁLISIS\npor qué pasó\n4. RECOMENDACIONES\nhacer algo"
    sections, _ = segment(text)
    assert "lo que pasó" in sections.get("hechos", "")
    assert "hacer algo" in sections.get("recomendaciones", "")
    assert "hacer algo" not in sections.get("analisis", "")


def test_segment_saca_las_recomendaciones_del_resumen():
    # el RESUMEN suele terminar con la tabla de recomendaciones: no debe entrar en la entrada del modelo
    text = "1. RESUMEN\nDescarriló un tren.\nRecomendaciones\nDestinatario\n44/08-1\nQue se garantice X\n2. HECHOS\nhechos"
    sections, _ = segment(text)
    assert "Que se garantice" not in sections["resumen"]
    assert "Que se garantice" in sections["recomendaciones"]
    assert "hechos" in sections["hechos"]


# --- Modelos de texto -----------------------------------------------------------------------------
def test_chunk_parte_en_fragmentos_de_tamano_fijo():
    words = " ".join(f"w{i}" for i in range(450))
    parts = chunk(words, size=200)
    assert [len(p.split()) for p in parts] == [200, 200, 50]
    assert chunk("") == [""]


def test_doc_vectors_es_la_media_de_los_fragmentos():
    emb = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 5.0]])
    idx = np.array([0, 0, 1])
    np.testing.assert_allclose(doc_vectors(emb, idx, 2), [[2.0, 1.0], [5.0, 5.0]])


def test_pesos_de_recencia():
    from src.text.train_embeddings import recency_weights
    np.testing.assert_allclose(recency_weights([2015, 2013, 2011], 2), [1.0, np.exp(-1), np.exp(-2)])
    np.testing.assert_allclose(recency_weights([2006, 2015], None), [1.0, 1.0])


def test_fit_recent_con_pesos_uno_igual_que_sin_pesos():
    from src.text.train_embeddings import fit_recent, make_model
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(60, 5)), (rng.random((60, 7)) > 0.5).astype(int)
    a = fit_recent(0.1, None, X, Y, np.full(60, 2010)).predict_proba(X)
    np.testing.assert_allclose(a, make_model(0.1).fit(X, Y).predict_proba(X), atol=1e-6)


def test_metrics_prediccion_perfecta():
    Y = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1, 0]] * 3)
    summary, auc = metrics(Y, Y.astype(float))
    assert summary["f1_macro"] == 1.0 and summary["hamming"] == 0.0
    assert set(auc) == set(CATEGORIES)


def test_descomposicion_por_fragmentos_es_exacta():
    """La suma de contribuciones de los fragmentos + constante reproduce el logit del pipeline (text_local)."""
    from src.text.train_embeddings import make_model
    from src.xai.text_sanity import linear_params

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 16))
    Y = (X[:, :7] + rng.normal(scale=0.5, size=(80, 7)) > 0).astype(int)
    pipe = make_model(1.0).fit(X, Y)
    W, b = linear_params(pipe)
    chunks = rng.normal(size=(5, 16))  # un "informe" de 5 fragmentos
    contrib = chunks @ W.T / len(chunks)
    proba = pipe.predict_proba(chunks.mean(axis=0, keepdims=True))[0]
    np.testing.assert_allclose(contrib.sum(axis=0) + b, np.log(proba / (1 - proba)), atol=1e-6)


def test_mask_sustituye_contexto_y_conserva_contenido():
    out = mask("El 12 de agosto de 2009 Adif detectó en Ourense una rotura de carril en el PK 84+892.")
    assert "NUM" in out and "MES" in out and "ORG" in out and "LUGAR" in out
    assert "rotura de carril" in out
    assert "2009" not in out and "adif" not in out and "ourense" not in out


# --- Insights -------------------------------------------------------------------------------------------
def test_split_recommendations_por_numero_y_sin_destinatarios():
    section = ("6. RECOMENDACIONES Destinatario final Número Recomendación Agencia Estatal de Seguridad Ferroviaria "
               "Adif 09/2021 - 1 Definir procedimientos específicos para la autorización de rebase de las señales de salida. "
               "AESF Adif 09/2021-2 Incidir en las sesiones formativas impartidas a los responsables de circulación del CTC. "
               "Madrid, 3 de marzo de 2022")
    recs = split_recommendations(section)
    assert len(recs) == 2
    assert recs[0].startswith("Definir procedimientos")
    assert not any("Agencia Estatal" in r or "Madrid" in r for r in recs)


def test_reiteracion_y_referencia_a_expediente():
    text = "Se reitera la recomendación hecha en el expediente 24/11: Establecer pautas de actuación."
    m = REITERATION.search(text)
    assert m and m.group(0).lower() == "se reitera"
    assert PREVIOUS_REF.findall(text[m.end():]) == ["24/11"]
    assert PREVIOUS_REF.findall("recomendación de la CIAF 28/15-2: que se elabore") == ["28/15-2"]


def test_clean_quita_referencias_y_bloques_de_recomendaciones():
    from src.text.clean import clean_recommendations
    text = ("Causa: rebase de señal. Ver Recomendación 64/2024-1, Recomendación 64/2024-2 y Recomendación 64/2024-7\n"
            "Contributing factor [SEE RECOMMENDATION No. 2].\n"
            "7 Recomendaciones\nSe establecen 2 recomendaciones a la AESF:\nExtender las prescripciones.\n"
            "Comisión de Investigación de Accidentes Ferroviarios\n6 •\nImplantar calces.\n"
            "Informe Final 108/2022\n8 CONCLUSIONS\nThe driver.\n"
            "Recomendaciones dadas las características del suceso, no se establecen recomendaciones.\n"
            "La Recomendación de seguridad nº 38/2017-1, que se propone en este informe, se basa en el ACI.\n"
            "Destinatario\nNúmero\n"
            "Según la Recomendación técnica 2/2014 de la DGF y su recomendación 5ª. (Recomendación 10/2016 – 1).")
    out = clean_recommendations(text)
    for leak in ("64/2024", "10/2016", "38/2017", "se basa en el ACI", "Implantar calces", "Destinatario", "( )", "SEE RECOMMENDATION", "Extender las prescripciones", "no se establecen"):
        assert leak not in out
    for keep in ("rebase de señal", "8 CONCLUSIONS", "The driver", "Recomendación técnica 2/2014", "recomendación 5ª"):
        assert keep in out


# --- Puente ---------------------------------------------------------------------------------------------
def test_term_domains_lexico_manual():
    vocab = np.array(["broken rail", "signal", "air hose", "failed to", "grade crossing", "the train", "switch"])
    dom = term_domains(vocab, manual_lexicon())
    assert list(dom) == ["T", "S", "E", "H", "M", "", ""]  # "switch" es ambiguo y queda sin dominio


# --- Integridad de los datos (solo si existen) ---------------------------------------------------------
@datos
def test_entrada_del_modelo_no_contiene_las_recomendaciones():
    data = pd.read_parquet(DATA)
    sec = pd.read_json(SECTIONS, lines=True)[["file", "sec_recomendaciones"]].dropna()
    both = data.merge(sec, on="file")
    leaks = [r.occurrence_id for r in both.itertuples()
             if len(r.sec_recomendaciones) > 200 and r.sec_recomendaciones[50:250] in r.text]
    assert leaks == [], f"la sección de recomendaciones aparece en la entrada de: {leaks}"


@datos
def test_entrada_del_modelo_sin_referencias_a_sus_recomendaciones():
    data = pd.read_parquet(DATA)
    pat = (r"(?i)(?:ver|see)\s+recom|recomendaci[oó]n\s+n?[ºo°]?\.?\s*\d+/\d+-\d|recommendation\s+(?:no\.\s*)?\d+/\d+-\d"
           r"|se\s+establecen\s+(?:las\s+siguientes|\d+)\s+recomendaciones|no\s+se\s+establecen\s+recomendaciones")
    leaks = data.loc[data["text"].str.contains(pat, regex=True), "occurrence_id"].tolist()
    assert leaks == [], f"referencias a las recomendaciones en la entrada de: {leaks}"


@datos
def test_angrois_fuera_del_entrenamiento_y_un_informe_por_investigacion():
    from src.text.train_baseline import ANGROIS, load
    data = load()
    assert ANGROIS not in set(data["occurrence_id"])
    full = pd.read_parquet(DATA)
    assert full["occurrence_id"].is_unique
    assert set(full[CATEGORIES].stack().unique()) <= {0, 1}
