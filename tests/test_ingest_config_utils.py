"""
Pruebas unitarias para ingest.config y ingest.utils.
"""
import uuid
from pathlib import Path
import pytest

from ingest.config import (
    LayoutConfig,
    fusionar,
    pagina_excluida,
)
from ingest.utils import (
    bloque_en_zona,
    calcular_sha256,
    contar_bloques,
    es_cursiva,
    es_negrita,
    fusionar_zonas,
    id_fragmento,
    linea_en_zona,
    normalizar,
    se_tocan,
    solape,
)


# ============================================================================
# Tests de ingest.config
# ============================================================================

def test_fusionar_claves_simples():
    base = {"a": 1, "b": "hola", "c": 3}
    cambios = {"b": "mundo", "d": 4}
    resultado = fusionar(base, cambios)
    assert resultado == {"a": 1, "b": "mundo", "c": 3, "d": 4}
    assert base == {"a": 1, "b": "hola", "c": 3}  # Base no se muta


def test_fusionar_diccionarios_anidados():
    base = {
        "layout": {"margen": 10, "columnas": 2},
        "version": "1.0",
    }
    cambios = {
        "layout": {"columnas": 1, "nuevo": True},
        "extra": 42,
    }
    resultado = fusionar(base, cambios)
    assert resultado["layout"] == {"margen": 10, "columnas": 1, "nuevo": True}
    assert resultado["version"] == "1.0"
    assert resultado["extra"] == 42


def test_pagina_excluida():
    config = {
        "desfase_pagina_impresa": -1,
        "paginas_excluidas": [[1, 5], [100, 105]],
    }
    # numero_pdf = 2 -> impresa = 2 + (-1) = 1 (dentro de [1, 5])
    assert pagina_excluida(2, config) is True
    # numero_pdf = 6 -> impresa = 5 (dentro de [1, 5])
    assert pagina_excluida(6, config) is True
    # numero_pdf = 7 -> impresa = 6 (fuera)
    assert pagina_excluida(7, config) is False
    # numero_pdf = 101 -> impresa = 100 (dentro de [100, 105])
    assert pagina_excluida(101, config) is True
    # Sin páginas excluidas
    assert pagina_excluida(10, {}) is False


def test_layout_config_defaults():
    cfg = LayoutConfig()
    assert cfg.zona_margen == 0.12
    assert cfg.repeticion_min == 0.3
    assert cfg.forzar is False
    assert cfg.negrita_flag == (1 << 4)
    assert cfg.cursiva_flag == (1 << 1)


# ============================================================================
# Tests de ingest.utils
# ============================================================================

def test_normalizar():
    assert normalizar("Movement Phase 12 - Turn 3") == "movement phase # - turn #"
    assert normalizar("   Regla 1   ") == "regla #"
    assert normalizar("Sin Numeros") == "sin numeros"


def test_es_negrita():
    cfg = LayoutConfig()
    # Con flag activo
    assert es_negrita({"flags": cfg.negrita_flag, "font": "Arial"}, cfg) is True
    # Sin flag pero con "bold" en el nombre de la fuente
    assert es_negrita({"flags": 0, "font": "CaslonAntique-Bold"}, cfg) is True
    # Ni flag ni nombre
    assert es_negrita({"flags": 0, "font": "CaslonAntique-Regular"}, cfg) is False
    # Fuente de títulos declarada en el override
    cfg = LayoutConfig(fuentes_titulo=("OldNewspaperTypes-SC700",))
    assert es_negrita({"flags": 0, "font": "OldNewspaperTypes-SC700"}, cfg) is True


def test_es_cursiva():
    cfg = LayoutConfig()
    # Con flag activo
    assert es_cursiva({"flags": cfg.cursiva_flag, "font": "Arial"}, cfg) is True
    # Sin flag pero con "italic" en el nombre de la fuente
    assert es_cursiva({"flags": 0, "font": "MinionPro-Italic"}, cfg) is True
    # Ni flag ni nombre
    assert es_cursiva({"flags": 0, "font": "MinionPro-Regular"}, cfg) is False


def test_calcular_sha256(tmp_path):
    archivo = tmp_path / "test.txt"
    contenido = b"Warhammer The Old World RAG Bot"
    archivo.write_bytes(contenido)

    import hashlib
    esperado = hashlib.sha256(contenido).hexdigest()
    assert calcular_sha256(archivo) == esperado


def test_contar_bloques():
    # Bloques: [(x0, ancho), ...]
    bloques = [
        (0.1, 0.4),   # estrecho izquierda (< 0.55 y x0 < 0.45)
        (0.2, 0.3),   # estrecho izquierda
        (0.6, 0.35),  # estrecho derecha (< 0.55 y x0 >= 0.45)
        (0.05, 0.9),  # ancho completo (ancho >= 0.55)
    ]
    izq, der, anchos = contar_bloques(bloques)
    assert izq == 2
    assert der == 1
    assert anchos == 1


def test_se_tocan():
    # Coordenadas [x0, y0, x1, y1]
    a = [10.0, 10.0, 50.0, 50.0]
    b = [20.0, 20.0, 60.0, 60.0]
    assert se_tocan(a, b, margen=6.0) is True

    # No se tocan horizontalmente
    c = [60.0, 10.0, 90.0, 50.0]
    assert se_tocan(a, c, margen=6.0) is False

    # Separados verticalmente por 4 puntos: con margen=6 se tocan, con margen=2 no
    d = [10.0, 54.0, 50.0, 80.0]
    assert se_tocan(a, d, margen=6.0) is True
    assert se_tocan(a, d, margen=2.0) is False


def test_fusionar_zonas():
    z1 = [0.0, 0.0, 10.0, 10.0]
    z2 = [5.0, 5.0, 20.0, 20.0]
    z3 = [100.0, 100.0, 120.0, 120.0]

    resultado = fusionar_zonas([z1, z2, z3], margen=2.0)
    assert len(resultado) == 2
    # La unión de z1 y z2 debe ser [0, 0, 20, 20]
    assert [0.0, 0.0, 20.0, 20.0] in resultado
    assert z3 in resultado


def test_solape():
    assert solape((10.0, 30.0), [20.0, 40.0]) == 10.0
    assert solape((10.0, 20.0), [25.0, 35.0]) < 0  # no se tocan


def test_linea_en_zona():
    zona = [10.0, 10.0, 100.0, 100.0]
    # Centro en (30, 30) -> dentro
    assert linea_en_zona({"bbox": [20.0, 20.0, 40.0, 40.0]}, zona) is True
    # Centro en (150, 150) -> fuera
    assert linea_en_zona({"bbox": [140.0, 140.0, 160.0, 160.0]}, zona) is False
    # Borde con holgura
    assert linea_en_zona({"bbox": [100.0, 100.0, 102.0, 102.0]}, zona, holgura=2.0) is True


def test_bloque_en_zona():
    zonas = [
        [0.0, 0.0, 100.0, 100.0],
        [200.0, 200.0, 300.0, 300.0],
    ]
    # Bloque con 2 líneas: una en zona 0 y otra fuera -> 1/2 >= 50%
    bloque = {
        "lineas": [
            {"bbox": [10.0, 10.0, 30.0, 30.0]},
            {"bbox": [500.0, 500.0, 520.0, 520.0]},
        ]
    }
    assert bloque_en_zona(bloque, zonas) == 0

    # Bloque sin suficientes líneas dentro
    bloque_fuera = {
        "lineas": [
            {"bbox": [500.0, 500.0, 520.0, 520.0]},
            {"bbox": [600.0, 600.0, 620.0, 620.0]},
        ]
    }
    assert bloque_en_zona(bloque_fuera, zonas) is None


def test_id_fragmento_determinismo():
    frag_a = {
        "documento": "Rulebook.pdf",
        "version": "1.0",
        "seccion_txt": "Combat Phase",
        "texto": "Units fight in initiative order.",
    }
    id_1 = id_fragmento(frag_a)
    id_2 = id_fragmento(frag_a)
    assert id_1 == id_2
    # Debe ser un UUID válido
    val = uuid.UUID(id_1)
    assert val.version == 5

    # Si cambia cualquier campo, el ID cambia
    frag_b = dict(frag_a, version="1.1")
    assert id_fragmento(frag_b) != id_1

    frag_c = dict(frag_a, texto="Otro texto")
    assert id_fragmento(frag_c) != id_1
