"""Pruebas de rag.glosario (sin Ollama)."""
from rag.glosario import normalizar, terminos_en

PARES = sorted([("habilidad de armas", "Weapon Skill (WS)"), ("armas", "Weapons"),
                ("hostigadores", "Skirmishers")], key=lambda p: -len(p[0]))


def test_normalizar_quita_tildes_y_mayusculas():
    assert normalizar("Pánico ÁRBOL") == "panico arbol"


def test_prefiere_la_forma_mas_larga():
    assert terminos_en("¿Qué Habilidad de Armas tienen?", PARES) == ["Weapon Skill (WS)"]


def test_solo_palabras_completas():
    assert terminos_en("¿Armaste a los hostigadores?", PARES) == ["Skirmishers"]


def test_sin_coincidencias():
    assert terminos_en("¿Cuánto mide el tablero?", PARES) == []