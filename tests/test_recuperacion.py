"""
Pruebas unitarias para eval.recuperacion: evaluación de retrieval RAG y métricas.
"""
from unittest.mock import MagicMock, patch
import pytest

from qdrant_client import models

from eval.recuperacion import (
    CORTES,
    K,
    LIBRO_A_DOCUMENTO,
    acierta,
    comprobar_libros,
    evaluar,
    metricas,
    paginas_esperadas,
    rango_primer_acierto,
)


def test_comprobar_libros_valido():
    preguntas = [
        {"id": "q1", "libro": "Warhammer: The Old World (reglamento)"},
        {"id": "q2", "libro": "Forces of Fantasy"},
        {"id": "q3", "libro": "Ravening Hordes"},
    ]
    # No debe lanzar excepción
    comprobar_libros(preguntas)


def test_comprobar_libros_invalido():
    preguntas = [
        {"id": "q1", "libro": "Libro Desconocido 40k"},
    ]
    with pytest.raises(ValueError, match="Libros sin documento en LIBRO_A_DOCUMENTO"):
        comprobar_libros(preguntas)


def test_paginas_esperadas_impresa():
    pregunta = {
        "id": "q1",
        "libro": "Warhammer: The Old World (reglamento)",
        "paginas": [95, 96],
        "numeracion": "impresa",
    }
    # Con numeración impresa, no aplica desfase
    assert paginas_esperadas(pregunta) == [95, 96]


@patch("eval.recuperacion.desfase", return_value=-1)
def test_paginas_esperadas_pdf(mock_desfase):
    pregunta = {
        "id": "q2",
        "libro": "Warhammer: The Old World (reglamento)",
        "paginas": [100],
        "numeracion": "pdf",
    }
    # En PDF se le suma el desfase (-1): 100 + (-1) = 99
    assert paginas_esperadas(pregunta) == [99]


@patch("eval.recuperacion.desfase", return_value=-1)
def test_acierta_exito_y_fallo(mock_desfase):
    pregunta = {
        "id": "q1",
        "libro": "Warhammer: The Old World (reglamento)",
        "paginas": [100],  # con desfase -1 -> página esperada impresa: 99
        "numeracion": "pdf",
    }

    # Fragmento que cubre la página 99 del documento correcto
    payload_acierto = {
        "documento": "Warhammer The Old World - Rulebook.pdf",
        "pagina_inicio": 90,
        "pagina_fin": 105,
    }
    assert acierta(payload_acierto, pregunta) is True

    # Fragmento de otro documento
    payload_otro_doc = {
        "documento": "Forces of Fantasy.pdf",
        "pagina_inicio": 90,
        "pagina_fin": 105,
    }
    assert acierta(payload_otro_doc, pregunta) is False

    # Fragmento del documento correcto pero fuera de rango de páginas
    payload_fuera_rango = {
        "documento": "Warhammer The Old World - Rulebook.pdf",
        "pagina_inicio": 120,
        "pagina_fin": 130,
    }
    assert acierta(payload_fuera_rango, pregunta) is False


def test_rango_primer_acierto():
    pregunta = {
        "id": "q1",
        "libro": "Forces of Fantasy",
        "paginas": [50],
        "numeracion": "impresa",
    }

    punto1 = models.ScoredPoint(
        id="1",
        version=1,
        score=0.9,
        payload={"documento": "Forces of Fantasy.pdf", "pagina_inicio": 10, "pagina_fin": 20},
    )
    punto2 = models.ScoredPoint(
        id="2",
        version=1,
        score=0.85,
        payload={"documento": "Forces of Fantasy.pdf", "pagina_inicio": 45, "pagina_fin": 55},
    )
    punto3 = models.ScoredPoint(
        id="3",
        version=1,
        score=0.80,
        payload={"documento": "Forces of Fantasy.pdf", "pagina_inicio": 50, "pagina_fin": 60},
    )

    # El punto 2 acierta primero (posición 2 en 1-indexed)
    assert rango_primer_acierto([punto1, punto2, punto3], pregunta) == 2

    # Si ninguno acierta, devuelve None
    assert rango_primer_acierto([punto1], pregunta) is None


def test_metricas_calculo():
    # n = 4 preguntas
    # Pregunta 1: rango 1
    # Pregunta 2: rango 2
    # Pregunta 3: rango None (no encontrada)
    # Pregunta 4: rango 4
    rangos = [1, 2, None, 4]
    res = metricas(rangos)

    assert res["hit@1"] == 1 / 4  # 0.25
    assert res["hit@3"] == 2 / 4  # 0.50 (rangos 1 y 2)
    assert res["hit@5"] == 3 / 4  # 0.75 (rangos 1, 2 y 4)
    assert res["hit@10"] == 3 / 4  # 0.75
    # MRR@10 = (1/1 + 1/2 + 0 + 1/4) / 4 = 1.75 / 4 = 0.4375
    assert res[f"MRR@{K}"] == pytest.approx(0.4375)


def test_metricas_vacio():
    assert metricas([]) == {}


def test_metricas_todo_aciertos():
    rangos = [1, 1, 1]
    res = metricas(rangos)
    assert res["hit@1"] == 1.0
    assert res["hit@10"] == 1.0
    assert res[f"MRR@{K}"] == 1.0


def test_evaluar_con_mock():
    # Simular cliente Qdrant
    mock_qdrant = MagicMock()

    # Pregunta de prueba
    pregunta = {
        "id": "q_test_1",
        "libro": "Warhammer: The Old World (reglamento)",
        "paginas": [100],
        "numeracion": "impresa",
    }

    # Vector dummy (array-like con tolist())
    mock_vector = MagicMock()
    mock_vector.tolist.return_value = [0.1] * 1024

    # Puntos devueltos por query_points
    punto_acierto = models.ScoredPoint(
        id="p1",
        version=1,
        score=0.92,
        payload={
            "documento": "Warhammer The Old World - Rulebook.pdf",
            "pagina_inicio": 98,
            "pagina_fin": 102,
        },
    )
    mock_response = MagicMock()
    mock_response.points = [punto_acierto]
    mock_qdrant.query_points.return_value = mock_response

    resultado = evaluar(
        qdrant=mock_qdrant,
        coleccion="test_coleccion",
        vectores=[mock_vector],
        preguntas=[pregunta],
        etiqueta="test",
    )

    assert resultado["n"] == 1
    assert resultado["metricas"]["hit@1"] == 1.0
    assert resultado["fallos"] == []
    assert resultado["rangos"]["q_test_1"] == 1
    mock_qdrant.query_points.assert_called_once()
