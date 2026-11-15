from collections import Counter

from ingest.verify import (
    clave_titulo, comparar_pagina, comprobar_marcador, en_orden, palabras, reconciliar_partidas,
)


def test_palabras_ignora_puntuacion_y_mayusculas():
    assert palabras("• Sub-phase: “We’re” | 24\"") == ["sub", "phase", "we", "re", "24"]


def test_reconciliar_capitular():
    # El PDF trae "T" y "he"; el JSONL, "The".
    faltan, sobran = Counter({"t": 1, "he": 1}), Counter({"the": 1})
    reconciliar_partidas(faltan, sobran)
    assert not faltan and not sobran


def test_reconciliar_palabras_pegadas():
    # PyMuPDF devuelve "ToHit"; el JSONL, "To Hit".
    faltan, sobran = Counter({"tohit": 1}), Counter({"to": 1, "hit": 1})
    reconciliar_partidas(faltan, sobran)
    assert not faltan and not sobran


def test_reconciliar_no_inventa_parejas():
    faltan, sobran = Counter({"t": 1}), Counter({"the": 1})
    reconciliar_partidas(faltan, sobran)
    assert faltan == {"t": 1} and sobran == {"the": 1}


def test_comparar_pagina_identica():
    r = comparar_pagina(["roll", "to", "hit"], ["to", "hit", "roll"], [], [])
    assert not r["perdidas"] and not r["sobrantes"]


def test_comparar_pagina_detecta_perdida_y_duplicado():
    r = comparar_pagina(["roll", "to", "hit"], ["roll", "roll", "to"], [], [])
    assert r["perdidas"] == {"hit": 1}
    assert r["sobrantes"] == {"roll": 1}


def test_comparar_pagina_descartadas_no_cuentan_como_perdidas():
    r = comparar_pagina(["magic", "magic", "table"], ["magic"], ["magic"], ["table"])
    assert (r["ocultas"], r["giradas"]) == (1, 1)
    assert not r["perdidas"] and not r["sobrantes"]


def test_comparar_pagina_texto_oculto_extraido_es_sobrante():
    r = comparar_pagina(["magic", "magic"], ["magic", "magic"], ["magic"], [])
    assert r["sobrantes"] == {"magic": 1}


def test_en_orden():
    assert en_orden(["a", "b", "a", "c"], Counter({"a": 1, "c": 1})) == ["a", "c"]


def test_clave_titulo():
    assert clave_titulo("The Plain of L’Anguille") == clave_titulo("THE PLAIN OF L’ANGUILLE")


def test_comprobar_marcador():
    registros = [
        {"tipo": "encabezado", "texto": "MODEL PROFILES"},
        {"tipo": "encabezado", "texto": "THE LONELY TOWER – COMMAND & CONTROL –"},
        {"tipo": "parrafo", "texto": "HOW TO PLAY – THE CORE RULES"},
    ]
    assert comprobar_marcador("Model Profiles", registros)[0] == "exacto"
    assert comprobar_marcador("The Lonely Tower", registros)[0] == "parcial"
    assert comprobar_marcador("Core Rules", registros)[0] == "otro tipo"
    assert comprobar_marcador("Dice", registros)[0] == "no encontrado"
