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