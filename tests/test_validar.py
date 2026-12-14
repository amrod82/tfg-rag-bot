"""Pruebas unitarias para rag.validar: validación del JSON, citas y frase RF6."""
from rag.prompt import NO_ENCONTRADO
from rag.validar import es_no_encontrado, sin_informacion, validar

FRAGMENTOS = [
    {
        "id": "uuid-1",
        "documento": "Warhammer The Old World - Rulebook.pdf",
        "pagina_inicio": 119,
        "pagina_fin": 120,
        "seccion_txt": "Movement Phase > Marching",
        "texto": "A unit may march up to twice its Movement value.",
    },
    {
        "id": "uuid-2",
        "documento": "Warhammer The Old World - FAQ y Erratas.pdf",
        "pagina_inicio": 4,
        "pagina_fin": 4,
        "seccion_txt": "Movement Phase",
        "texto": "Q: Can a unit march within 8 inches? A: Only after passing a Leadership test.",
    },
]

MAPA = {"F1": "uuid-1", "F2": "uuid-2"}


def test_es_no_encontrado_tolera_mayusculas_espacios_y_punto():
    assert es_no_encontrado(NO_ENCONTRADO) is True
    assert es_no_encontrado(f"  {NO_ENCONTRADO.lower()}  ") is True
    assert es_no_encontrado(NO_ENCONTRADO.rstrip("?") + ".") is False


def test_sin_informacion_con_y_sin_motivo():
    r = sin_informacion()
    assert r == {
        "respuesta": NO_ENCONTRADO,
        "encontrada": False,
        "citas": [],
        "avisos": [],
        "respuesta_descartada": None,
    }
    r_motivo = sin_informacion("umbral", respuesta_descartada="inventada")
    assert r_motivo["avisos"] == ["umbral"]
    assert r_motivo["respuesta_descartada"] == "inventada"


def test_validar_json_invalido():
    res = validar("no es json", MAPA, FRAGMENTOS)
    assert res["encontrada"] is False
    assert res["respuesta"] == NO_ENCONTRADO
    assert res["avisos"] == ["json_invalido"]
    assert res["citas"] == []


def test_validar_respuesta_con_citas_normalizadas_y_deduplicadas():
    contenido = '{"respuesta": "  Pueden marchar al doble de M.  ", "citas": [" f1 ", "F1", "f2"]}'
    res = validar(contenido, MAPA, FRAGMENTOS)
    assert res["encontrada"] is True
    assert res["respuesta"] == "Pueden marchar al doble de M."
    assert [c["etiqueta"] for c in res["citas"]] == ["F1", "F2"]
    assert [c["id"] for c in res["citas"]] == ["uuid-1", "uuid-2"]
    assert res["avisos"] == []


def test_validar_descarta_citas_inexistentes_conservando_validas():
    contenido = '{"respuesta": "Texto válido.", "citas": ["F1", "F9"]}'
    res = validar(contenido, MAPA, FRAGMENTOS)
    assert res["encontrada"] is True
    assert [c["etiqueta"] for c in res["citas"]] == ["F1"]
    assert res["avisos"] == ["cita_invalida:F9"]


def test_validar_sin_citas_validas_descarta_respuesta():
    contenido = '{"respuesta": "Creo que sí.", "citas": ["F9"]}'
    res = validar(contenido, MAPA, FRAGMENTOS)
    assert res["encontrada"] is False
    assert res["respuesta"] == NO_ENCONTRADO
    assert res["citas"] == []
    assert res["respuesta_descartada"] == "Creo que sí."
    assert res["avisos"] == ["cita_invalida:F9", "sin_citas"]


def test_validar_rf6_con_citas_emite_aviso():
    contenido = f'{{"respuesta": "{NO_ENCONTRADO}", "citas": ["F1"]}}'
    res = validar(contenido, MAPA, FRAGMENTOS)
    assert res["encontrada"] is False
    assert res["citas"] == []
    assert res["avisos"] == ["rf6_con_citas"]


def test_no_encontrado_en_ingles():
    from rag.prompt import NO_ENCONTRADO_EN
    # El LLM puede contestar la frase en inglés: también es "no encontrado".
    assert es_no_encontrado(NO_ENCONTRADO_EN) is True
    # Y la respuesta por defecto sale en el idioma pedido.
    assert sin_informacion("umbral", idioma="en")["respuesta"] == NO_ENCONTRADO_EN
    