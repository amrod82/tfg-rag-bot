"""
Pruebas unitarias para eval.umbral: agrupación y tasas por umbral (sin GPU ni Qdrant).
"""
import pytest

from eval.umbral import grupo, proporcion, tasas


def registro(conjunto, rerank, categoria=None, idioma="es"):
    return {"conjunto": conjunto, "categoria": categoria, "solapa_tow": False,
            "idioma": idioma, "rerank_max": rerank}


REGS = [
    registro("reglamento", 0.90),
    registro("reglamento", 0.20),
    registro("faq", 0.60),
    registro("fuera", 0.01, "ajena"),
    registro("fuera", 0.70, "otro_juego"),
    registro("fuera", 0.30, "inexistente"),
]


def test_grupo():
    assert grupo(registro("faq", 0.5)) == "faq"
    assert grupo(registro("fuera", 0.5, "ajena")) == "ajena"


def test_proporcion_vacia():
    assert proporcion([], lambda r: True) is None


def test_tasas_umbral_intermedio():
    t = tasas(REGS, "rerank_max", 0.5)
    assert t["reglamento"] == pytest.approx(0.5)
    assert t["faq"] == pytest.approx(1.0)
    assert t["ajena"] == pytest.approx(1.0)
    assert t["otro_juego"] == pytest.approx(0.0)
    assert t["inexistente"] == pytest.approx(1.0)
    assert t["dentro"] == pytest.approx(2 / 3)
    assert t["fuera"] == pytest.approx(2 / 3)


def test_tasas_extremos():
    cero = tasas(REGS, "rerank_max", 0.0)
    assert cero["dentro"] == 1.0 and cero["fuera"] == 0.0
    alto = tasas(REGS, "rerank_max", 0.95)
    assert alto["dentro"] == 0.0 and alto["fuera"] == 1.0


def test_tasas_por_idioma_y_grupo_vacio():
    t = tasas(REGS + [registro("faq", 0.9, idioma="en")], "rerank_max", 0.5, idioma="en")
    assert t["faq"] == 1.0
    assert t["reglamento"] is None and t["fuera"] is None


def test_preguntas_del_corpus_existen():
    from eval.umbral import cargar_preguntas
    from ingest.corpus import corpus_activo
    for archivo in corpus_activo().preguntas.values():
        assert cargar_preguntas(archivo)      # cada fichero del yaml existe y no está vacío
