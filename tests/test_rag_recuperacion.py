from types import SimpleNamespace

import rag.recuperacion as rec
from embeddings.config import RerankerConfig


class RerankerFalso:
    """Devuelve una puntuación fija por texto, sin cargar ningún modelo."""
    def __init__(self, puntuaciones):
        self.puntuaciones = puntuaciones

    def predict(self, pares, show_progress_bar=False):
        return [self.puntuaciones[texto] for _, texto in pares]


def fragmentos():
    # Orden de entrada = orden de la búsqueda densa.
    return [{"id": x, "texto": x, "seccion_txt": None, "score": s}
            for x, s in (("A", 0.7), ("B", 0.6), ("C", 0.5))]


def reordenar_con(monkeypatch, fusion):
    falso = RerankerFalso({"A": 0.1, "B": 0.5, "C": 0.9})   # opina lo contrario que el denso
    monkeypatch.setattr(rec, "cargar_reranker", lambda config: falso)
    config = SimpleNamespace(reranker=RerankerConfig(fusion=fusion, rrf_k=60))
    return [f["id"] for f in rec.reordenar("pregunta", fragmentos(), config)]


def test_reordenar_solo_reranker(monkeypatch):
    assert reordenar_con(monkeypatch, "ninguna") == ["C", "B", "A"]


def test_reordenar_rrf_equilibra(monkeypatch):
    assert reordenar_con(monkeypatch, "rrf") == ["A", "C", "B"]


def test_reordenar_vacio(monkeypatch):
    assert rec.reordenar("pregunta", [], None) == []

def test_seleccionar_umbral_con_reranker():
    # Con RRF el primero no es el de mayor score_rerank: se usa el máximo.
    frags = [{"score": 0.9, "score_rerank": 0.005}, {"score": 0.5, "score_rerank": 0.02}]
    assert rec.seleccionar(frags, 1, umbral=0.01, campo="score_rerank") == frags[:1]
    assert rec.seleccionar(frags, 1, umbral=0.05, campo="score_rerank") == []


def test_seleccionar_umbral_con_coseno_y_sin_umbral():
    frags = [{"score": 0.4}, {"score": 0.3}]
    assert rec.seleccionar(frags, 5, umbral=0.5) == []
    assert rec.seleccionar(frags, 1) == frags[:1]
    assert rec.seleccionar([], 5, umbral=0.5) == []


def frag(id_, rerank):
    return {"id": id_, "score": 0.5, "score_rerank": rerank}


def test_fusionar_una_sola_lista_no_cambia():
    lista = [frag("a", 0.9), frag("b", 0.1)]
    assert rec.fusionar([lista], rrf_k=60) == lista


def test_fusionar_sube_el_que_aparece_en_las_dos():
    espanol = [frag("a", 0.2), frag("b", 0.1)]
    traducida = [frag("c", 0.9), frag("b", 0.8)]
    resultado = rec.fusionar([espanol, traducida], rrf_k=60)
    # "b" aparece en las dos listas: 1/62 + 1/62 supera al 1/61 de "a" o de "c".
    assert [f["id"] for f in resultado] == ["b", "a", "c"]
    # De "b" se queda la copia con mayor score_rerank (la de la traducida), que es la que mira el umbral.
    assert resultado[0]["score_rerank"] == 0.8
