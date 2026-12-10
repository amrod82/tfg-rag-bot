"""
Pruebas unitarias para ingest.verify (verificación de extracción) y ingest.limpiar (borrado seguro).
"""
from collections import Counter
from pathlib import Path
import pytest

from ingest.config import ruta_raiz
from ingest.limpiar import (
    RutaProhibida,
    _stem,
    comprobar,
)
from ingest.verify import (
    clave_titulo,
    comparar_pagina,
    comprobar_marcador,
    palabras,
    reconciliar_partidas,
)


# ============================================================================
# Tests de ingest.verify
# ============================================================================

def test_verify_palabras():
    texto = "Sub-phase 12: Charge & Attack! (page 45)"
    resultado = palabras(texto)
    assert resultado == ["sub", "phase", "12", "charge", "attack", "page", "45"]


def test_reconciliar_partidas_capitulares():
    # El JSONL tiene "The" y el PDF en crudo tiene "t" y "he"
    sobran = Counter({"the": 1})
    faltan = Counter({"t": 1, "he": 1})

    reconciliar_partidas(faltan, sobran)
    assert sobran["the"] == 0
    assert faltan["t"] == 0
    assert faltan["he"] == 0


def test_reconciliar_partidas_pegadas():
    # El PDF en crudo tiene "ToHit" y el JSONL "to" y "hit"
    faltan = Counter({"tohit": 1})
    sobran = Counter({"to": 1, "hit": 1})

    reconciliar_partidas(faltan, sobran)
    assert faltan["tohit"] == 0
    assert sobran["to"] == 0
    assert sobran["hit"] == 0


def test_comparar_pagina():
    # Palabras de referencia (PDF), extraídas (JSONL), ocultas y giradas
    referencia = ["regla", "de", "combate", "oculta", "girada"]
    extraidas = ["regla", "de", "combate", "extra"]
    ocultas = ["oculta"]
    giradas = ["girada"]

    res = comparar_pagina(referencia, extraidas, ocultas, giradas)
    assert res["referencia"] == 5
    assert res["ocultas"] == 1
    assert res["giradas"] == 1
    # "extra" no estaba en referencia (descontando ocultas y giradas)
    assert res["sobrantes"]["extra"] == 1
    # Ninguna palabra legítima se ha perdido
    assert len(res["perdidas"]) == 0


def test_clave_titulo():
    assert clave_titulo("The Movement Phase!") == "the movement phase"
    assert clave_titulo("— Chapter 1: Basics —") == "chapter 1 basics"


def test_comprobar_marcador():
    registros = [
        {"tipo": "encabezado", "texto": "The Movement Phase"},
        {"tipo": "parrafo", "texto": "Special Rules: Stubborn"},
    ]

    # Coincidencia exacta
    estado, reg = comprobar_marcador("The Movement Phase", registros)
    assert estado == "exacto"
    assert reg["texto"] == "The Movement Phase"

    # Coincidencia parcial en encabezado
    estado, reg = comprobar_marcador("Movement Phase", registros)
    assert estado == "parcial"
    assert reg["texto"] == "The Movement Phase"

    # Presente en la página pero en párrafo normal ("otro tipo")
    estado, reg = comprobar_marcador("Stubborn", registros)
    assert estado == "otro tipo"
    assert reg["tipo"] == "parrafo"

    # No encontrado
    estado, reg = comprobar_marcador("Shooting Phase", registros)
    assert estado == "no encontrado"
    assert reg is None


# ============================================================================
# Tests de ingest.limpiar
# ============================================================================

def test_limpiar_stem():
    assert _stem("Warhammer The Old World - Rulebook.pdf") == "Warhammer The Old World - Rulebook"
    assert _stem("Forces of Fantasy") == "Forces of Fantasy"
    assert _stem("Documento.PDF") == "Documento"


def test_limpiar_comprobar_rutas_permitidas():
    raiz = ruta_raiz()
    rutas_seguras = [
        raiz / "data" / "bloques" / "test.jsonl",
        raiz / "data" / "fragmentos" / "test.jsonl",
        raiz / "config" / "corpus" / "tow" / "ingest" / "test.yaml",
    ]
    # No debe lanzar excepción
    comprobar(rutas_seguras)


def test_limpiar_comprobar_rutas_prohibidas():
    raiz = ruta_raiz()

    # Prohibido: data/pdf (los PDF originales con copyright)
    with pytest.raises(RutaProhibida):
        comprobar([raiz / "data" / "pdf" / "Rulebook.pdf"])

    # Prohibido: data/eval (los datasets de preguntas de evaluación)
    with pytest.raises(RutaProhibida):
        comprobar([raiz / "data" / "eval" / "recuperacion_reglas.json"])

    # Prohibido: config/corpus/tow/ingest/override (overrides manuales de maquetación)
    with pytest.raises(RutaProhibida):
        comprobar([raiz / "config" / "corpus" / "tow" / "ingest" / "override" / "custom.yaml"])

    # Prohibido: ficheros clave de configuración raíz
    with pytest.raises(RutaProhibida):
        comprobar([raiz / "config" / "corpus" / "tow" / "documentos.yaml"])

    with pytest.raises(RutaProhibida):
        comprobar([raiz / "config" / "rag.yaml"])

    # Prohibido: la raíz del proyecto
    with pytest.raises(RutaProhibida):
        comprobar([raiz])


@pytest.fixture
def usar_corpus(monkeypatch):
    """Activa un corpus solo durante el test (CORPUS + caché de corpus_activo limpia antes y después)."""
    from ingest.corpus import corpus_activo

    def activar(clave):
        monkeypatch.setenv("CORPUS", clave)
        corpus_activo.cache_clear()

    yield activar
    corpus_activo.cache_clear()          # monkeypatch restaura CORPUS; la caché se limpia a mano


def test_limpiar_no_toca_otro_corpus(usar_corpus):
    raiz = ruta_raiz()

    # Con tow (datos en data/), data/mansiones queda DENTRO de data/: aun así, prohibido.
    usar_corpus("tow")
    with pytest.raises(RutaProhibida):
        comprobar([raiz / "data" / "mansiones" / "bloques" / "x.jsonl"])
    comprobar([raiz / "data" / "bloques" / "x.jsonl"])                      # lo suyo, permitido

    # Con mansiones, lo permitido es su carpeta, y las salidas de tow quedan fuera.
    usar_corpus("mansiones")
    comprobar([raiz / "data" / "mansiones" / "bloques" / "x.jsonl"])
    with pytest.raises(RutaProhibida):
        comprobar([raiz / "data" / "bloques" / "x.jsonl"])
    with pytest.raises(RutaProhibida):
        comprobar([raiz / "data" / "mansiones" / "pdf" / "Guia.pdf"])      # sus PDF, nunca
