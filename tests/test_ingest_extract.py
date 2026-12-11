"""
Pruebas unitarias para ingest.extract: extracción, limpieza y estructuración.
"""
import pytest

from ingest.extract import (
    actualizar_ruta,
    agrupar_filas,
    clasificar_bloque,
    limpiar_texto,
    marcar_citas,
    nivel_linea,
    normalizar_espacios,
    partir_en_celdas,
    unir_capitulares,
    unir_titulos_partidos,
)


def test_nivel_linea():
    niveles = {24.0: 1, 18.0: 2, 14.0: 3}

    # Encabezado nivel 1 en negrita
    assert nivel_linea({"tamano": 24.0, "negrita": True}, niveles) == 1
    # Encabezado nivel 2 en negrita
    assert nivel_linea({"tamano": 18.0, "negrita": True}, niveles) == 2
    # Tamaño no configurado como encabezado
    assert nivel_linea({"tamano": 10.0, "negrita": True}, niveles) is None
    # Tamaño de encabezado pero sin negrita (no es título)
    assert nivel_linea({"tamano": 24.0, "negrita": False}, niveles) is None
    # Línea sin tamaño
    assert nivel_linea({"negrita": True}, niveles) is None


def test_marcar_citas():
    registros = [
        # Cita válida: empieza por “ y no negrita_inicial, seguida de autor en cursiva
        {
            "tipo": "parrafo",
            "texto": "“In the grim darkness of the far future...”",
            "negrita_inicial": False,
            "cursiva": False,
        },
        {
            "tipo": "parrafo",
            "texto": "— Ancient Inscription",
            "negrita_inicial": False,
            "cursiva": True,
        },
        # Regla con comillas pero negrita inicial (no debe marcarse como cita)
        {
            "tipo": "parrafo",
            "texto": "“We’re Not Paid to Fight”: A unit with this rule may flee.",
            "negrita_inicial": True,
            "cursiva": False,
        },
        {
            "tipo": "parrafo",
            "texto": "Standard infantry unit rules apply.",
            "negrita_inicial": False,
            "cursiva": False,
        },
    ]

    resultado = marcar_citas(registros)
    assert resultado[0]["tipo"] == "cita"
    assert resultado[1]["tipo"] == "cita"
    assert resultado[2]["tipo"] == "parrafo"
    assert resultado[3]["tipo"] == "parrafo"


def test_unir_titulos_partidos():
    registros = [
        {
            "tipo": "encabezado",
            "nivel": 1,
            "texto": "THE PLAIN OF L’ANGUILLE",
        },
        {
            "tipo": "encabezado",
            "nivel": 1,
            "texto": "– OPEN BATTLE –",
        },
        {
            "tipo": "parrafo",
            "texto": "Scenario description.",
        },
        {
            "tipo": "encabezado",
            "nivel": 2,
            "texto": "Special Rules",
        },
    ]

    unidos = unir_titulos_partidos(registros)
    # Deben haberse fusionado los dos primeros encabezados
    assert len(unidos) == 3
    assert unidos[0]["texto"] == "THE PLAIN OF L’ANGUILLE – OPEN BATTLE –"
    assert unidos[0]["nivel"] == 1
    assert unidos[1]["tipo"] == "parrafo"
    assert unidos[2]["texto"] == "Special Rules"


def test_unir_capitulares():
    registros = [
        {
            "tipo": "capitular",
            "texto": "T",
        },
        {
            "tipo": "parrafo",
            "texto": "he empire was divided into countless provinces.",
        },
        {
            "tipo": "parrafo",
            "texto": "Second paragraph.",
        },
    ]

    resultado = unir_capitulares(registros)
    assert len(resultado) == 2
    assert resultado[0]["texto"] == "The empire was divided into countless provinces."
    assert resultado[0]["tipo"] == "parrafo"
    assert resultado[1]["texto"] == "Second paragraph."


def test_actualizar_ruta():
    ruta: dict = {}

    r1 = {"tipo": "encabezado", "nivel": 1, "texto": "Reglas Básicas"}
    assert actualizar_ruta(ruta, r1) == ["Reglas Básicas"]

    r2 = {"tipo": "encabezado", "nivel": 2, "texto": "Fase de Movimiento"}
    assert actualizar_ruta(ruta, r2) == ["Reglas Básicas", "Fase de Movimiento"]

    r3 = {"tipo": "encabezado", "nivel": 3, "texto": "Cargas"}
    assert actualizar_ruta(ruta, r3) == ["Reglas Básicas", "Fase de Movimiento", "Cargas"]

    # Nuevo encabezado nivel 2 sustituye el anterior y elimina nivel 3
    r4 = {"tipo": "encabezado", "nivel": 2, "texto": "Fase de Disparo"}
    assert actualizar_ruta(ruta, r4) == ["Reglas Básicas", "Fase de Disparo"]

    # Párrafo normal no altera la ruta
    r5 = {"tipo": "parrafo", "texto": "Texto explicativo"}
    assert actualizar_ruta(ruta, r5) == ["Reglas Básicas", "Fase de Disparo"]


def test_normalizar_espacios():
    # Caracteres de control (\x08) y múltiples espacios
    entrada = "- Flails\x08       +1 point per model"
    assert normalizar_espacios(entrada) == "- Flails +1 point per model"

    # Preservar saltos de línea intencionados
    multilinea = "Línea 1    con espacios\nLínea 2\t\totros"
    assert normalizar_espacios(multilinea) == "Línea 1 con espacios\nLínea 2 otros"


def test_limpiar_texto():
    # Guion al final de línea con palabra compuesta
    texto_guion = "This happens in the sub-\nphase of the turn."
    assert limpiar_texto(texto_guion) == "This happens in the sub-phase of the turn."

    # Saltos de línea dentro de un párrafo se vuelven espacios
    texto_parrafo = "First sentence.\nSecond sentence continues here."
    assert limpiar_texto(texto_parrafo) == "First sentence. Second sentence continues here."

    # Lista con viñetas • en su propia línea
    texto_lista = "Options available:\n•\nGreat weapon\n•\nShield"
    esperado_lista = "Options available:\n• Great weapon\n• Shield"
    assert limpiar_texto(texto_lista) == esperado_lista


def test_partir_en_celdas():
    # Línea con spans simulando columnas separadas por un hueco ancho
    linea = {
        "bbox": [50.0, 100.0, 300.0, 115.0],
        "spans": [
            {"text": "Sword", "bbox": [50.0, 100.0, 80.0, 115.0]},
            {"text": "   ", "bbox": [80.0, 100.0, 120.0, 115.0]},  # ancho 40 > hueco
            {"text": "+1 S", "bbox": [120.0, 100.0, 150.0, 115.0]},
        ],
    }
    celdas = partir_en_celdas(linea, hueco=4.0)
    assert len(celdas) == 2
    assert celdas[0]["texto"] == "Sword"
    assert celdas[1]["texto"] == "+1 S"


def test_agrupar_filas():
    # Elementos en dos filas basadas en su coordenada y de base (bbox[3])
    elementos = [
        {"texto": "Col2-Fila1", "bbox": [150.0, 50.0, 200.0, 60.0]},
        {"texto": "Col1-Fila1", "bbox": [50.0, 50.0, 100.0, 60.5]},  # diff <= 2.0
        {"texto": "Col1-Fila2", "bbox": [50.0, 80.0, 100.0, 90.0]},
        {"texto": "Col2-Fila2", "bbox": [150.0, 80.0, 200.0, 90.2]},
    ]
    filas = agrupar_filas(elementos, tolerancia=2.0)
    assert len(filas) == 2
    # Fila 1 ordenada por x
    assert [e["texto"] for e in filas[0]] == ["Col1-Fila1", "Col2-Fila1"]
    # Fila 2 ordenada por x
    assert [e["texto"] for e in filas[1]] == ["Col1-Fila2", "Col2-Fila2"]


def test_clasificar_bloque_cursiva_solo_de_encabezado():
    bloque = {
        "bbox": [50.0, 50.0, 200.0, 120.0],
        "lineas": [
            {"texto": "Encabezado", "tamano": 18.0, "negrita": True, "cursiva": True, "fuente": "B"},
            {"texto": "Párrafo normal", "tamano": 9.0, "negrita": False, "cursiva": False, "fuente": "R"},
        ],
    }
    regs = clasificar_bloque(bloque, {18.0: 2})
    assert regs[0]["tipo"] == "encabezado" and regs[0]["cursiva"] is True
    assert regs[1]["tipo"] == "parrafo" and regs[1]["cursiva"] is False
