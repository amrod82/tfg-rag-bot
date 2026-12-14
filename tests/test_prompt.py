from ingest.corpus import Corpus
from rag.prompt import sistema, NO_ENCONTRADO

def corpus(idioma):
    return Corpus(clave="x", nombre="Juego X", datos="d", documentos="d.yaml",
                  ingest="i", coleccion="c", idioma_documentos=idioma)

def test_sistema_en():
    s = sistema(corpus("en"))
    assert "Juego X" in s and "Los fragmentos están en inglés" in s and NO_ENCONTRADO in s

def test_sistema_es():
    s = sistema(corpus("es"))
    assert "Los fragmentos están en español" in s and "(March)" not in s

def test_sistema_sin_huecos():
    s = sistema(corpus("en"))
    assert "{nombre}" not in s and "{regla_idioma}" not in s and "{no_encontrado}" not in s
    assert '{"respuesta": "...", "citas": ["F1"]}' in s       # llaves del ejemplo, simples

def test_sistema_no_encontrado_en_el_idioma_de_la_respuesta():
    from rag.prompt import NO_ENCONTRADO_EN
    assert NO_ENCONTRADO_EN in sistema(corpus("en"), "en")
    assert NO_ENCONTRADO in sistema(corpus("en"), "es")
