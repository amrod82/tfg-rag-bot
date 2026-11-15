"""Tablas: detección, celdas, columnas, alineación de filas y registro final."""
from ingest.extract import (
    alinear_filas, agrupar_filas, columnas_tabla, es_tabla, partir_en_celdas, registro_tabla,
)
from ingest.utils import bloque_en_zona, linea_en_zona

NIVELES = {24.0: 1, 12.0: 2, 10.0: 3}

# Posición x de las columnas de una tabla de armas: nombre, R, S, AP y reglas.
NOMBRE, R, S, AP, REGLAS = (58, 100), (180, 200), (210, 225), (240, 255), (270, 330)


def celda(texto, columna, base, tamano=9.0, negrita=False):
    """Celda o línea con el texto en el tramo (x0, x1) y la base indicada."""
    return {
        "texto": texto,
        "bbox": (columna[0], base - 9, columna[1], base),
        "tamano": tamano,
        "negrita": negrita,
    }


def tabla_de_armas():
    """Cabecera sin rótulo para el nombre y dos filas de datos."""
    return [
        celda("R", R, 10), celda("S", S, 10), celda("AP", AP, 10), celda("Special Rules", REGLAS, 10),
        celda("Handgun", NOMBRE, 21), celda('24"', R, 21), celda("4", S, 21), celda("-1", AP, 21),
        celda("Armour Bane (1)", REGLAS, 21),
        celda("Longbow", NOMBRE, 32), celda('30"', R, 32), celda("3", S, 32), celda("-", AP, 32),
        celda("Volley Fire", REGLAS, 32),
    ]


def alinear(celdas):
    return alinear_filas(agrupar_filas(celdas), columnas_tabla(celdas))


# --- partir_en_celdas -----------------------------------------------------

def span(texto, x0, x1):
    return {"text": texto, "bbox": (x0, 100, x1, 109)}


def test_partir_en_celdas_corta_por_el_espacio_ancho():
    # "Combat S+1" llega como una línea; entre las celdas hay un span de espacios de 7 pt.
    linea = {"bbox": (60, 100, 110, 109), "spans": [span("Combat", 60, 90), span("   ", 90, 97), span("S+1", 97, 110)]}

    assert partir_en_celdas(linea) == [
        {"texto": "Combat", "bbox": (60, 100, 90, 109)},
        {"texto": "S+1", "bbox": (97, 100, 110, 109)},
    ]


def test_partir_en_celdas_espacio_normal_no_corta():
    linea = {"bbox": (60, 100, 110, 109), "spans": [span("Roll", 60, 78), span(" ", 78, 80), span("To Hit", 80, 110)]}

    assert partir_en_celdas(linea) == [{"texto": "Roll To Hit", "bbox": (60, 100, 110, 109)}]


def test_partir_en_celdas_espacio_ancho_al_principio_o_al_final():
    # No deja celdas vacías.
    linea = {"bbox": (50, 100, 120, 109), "spans": [span("    ", 50, 60), span("Combat", 60, 90), span("    ", 90, 120)]}

    assert partir_en_celdas(linea) == [{"texto": "Combat", "bbox": (60, 100, 90, 109)}]


# --- es_tabla -------------------------------------------------------------

def test_es_tabla_filas_de_tres_celdas():
    assert es_tabla(tabla_de_armas(), NIVELES)


def test_es_tabla_tres_filas_de_dos_celdas():
    lineas = [
        celda("Infantry", NOMBRE, 10), celda("1", R, 10),
        celda("Cavalry", NOMBRE, 21), celda("2", R, 21),
        celda("Monster", NOMBRE, 32), celda("5", R, 32),
    ]
    assert es_tabla(lineas, NIVELES)


def test_es_tabla_un_parrafo_no_lo_es():
    lineas = [celda("uno", NOMBRE, 10), celda("dos", NOMBRE, 21), celda("tres", NOMBRE, 32)]
    assert not es_tabla(lineas, NIVELES)


def test_es_tabla_dos_filas_de_dos_celdas_no_bastan():
    lineas = [
        celda("Infantry", NOMBRE, 10), celda("1", R, 10),
        celda("Cavalry", NOMBRE, 21), celda("2", R, 21),
    ]
    assert not es_tabla(lineas, NIVELES)


def test_es_tabla_una_sola_fila_no_basta():
    # Una línea suelta partida en tres trozos a la misma altura.
    lineas = [celda("M", R, 10), celda("WS", S, 10), celda("BS", AP, 10)]
    assert not es_tabla(lineas, NIVELES)


def test_es_tabla_las_vinetas_no_cuentan_como_celda():
    # Una lista: cada elemento es una viñeta y su texto a la misma altura.
    lineas = [
        celda("•", (58, 62), 10), celda("Move.", (70, 200), 10),
        celda("•", (58, 62), 21), celda("Shoot.", (70, 200), 21),
        celda("•", (58, 62), 32), celda("Charge.", (70, 200), 32),
    ]
    assert not es_tabla(lineas, NIVELES)


def test_es_tabla_titulo_en_versalitas_no_lo_es():
    # "THE LONELY TOWER – COMMAND & CONTROL –" llega en trozos a la misma altura.
    lineas = [
        celda("THE LONELY", (58, 200), 30, tamano=24.0, negrita=True),
        celda("TOWER", (210, 300), 30, tamano=24.0, negrita=True),
        celda("–", (310, 320), 30, tamano=24.0, negrita=True),
        celda("COMMAND", (58, 200), 60, tamano=24.0, negrita=True),
        celda("&", (210, 220), 60, tamano=24.0, negrita=True),
        celda("CONTROL –", (230, 330), 60, tamano=24.0, negrita=True),
    ]
    assert not es_tabla(lineas, NIVELES)


# --- columnas_tabla -------------------------------------------------------

def test_columnas_tabla():
    assert columnas_tabla(tabla_de_armas()) == [[58, 100], [180, 200], [210, 225], [240, 255], [270, 330]]


def test_columnas_tabla_nota_que_cruza_no_las_fusiona():
    # La nota va la primera: las columnas no deben depender del orden de llegada.
    celdas = [celda("Notes: a Handgun cannot Volley Fire.", (58, 330), 43)] + tabla_de_armas()
    assert columnas_tabla(celdas) == [[58, 100], [180, 200], [210, 225], [240, 255], [270, 330]]


def test_columnas_tabla_celdas_de_distinto_ancho_amplian_la_columna():
    celdas = [celda("Bow", (58, 80), 10), celda("Great weapon", (58, 120), 21), celda("3", R, 10), celda("5", R, 21)]
    assert columnas_tabla(celdas) == [[58, 120], [180, 200]]


# --- alinear_filas --------------------------------------------------------

def test_alinear_filas_cabecera_sin_rotulo_en_la_primera_columna():
    assert alinear(tabla_de_armas()) == [
        ["", "R", "S", "AP", "Special Rules"],
        ["Handgun", '24"', "4", "-1", "Armour Bane (1)"],
        ["Longbow", '30"', "3", "-", "Volley Fire"],
    ]


def test_alinear_filas_celda_en_dos_renglones():
    # La segunda línea de "Special Rules" queda sola en su fila y se une a la de encima.
    celdas = tabla_de_armas()[:9] + [celda("Ponderous", REGLAS, 32)]

    assert alinear(celdas) == [
        ["", "R", "S", "AP", "Special Rules"],
        ["Handgun", '24"', "4", "-1", "Armour Bane (1) Ponderous"],
    ]


def test_alinear_filas_subtitulo_en_la_primera_columna():
    # "Infantry" solo en la primera columna es un subtítulo, no una continuación.
    celdas = tabla_de_armas()[:9] + [
        celda("Infantry", NOMBRE, 32),
        celda("Longbow", NOMBRE, 43), celda('30"', R, 43), celda("3", S, 43),
    ]

    assert alinear(celdas) == [
        ["", "R", "S", "AP", "Special Rules"],
        ["Handgun", '24"', "4", "-1", "Armour Bane (1)"],
        ["Infantry"],
        # Las celdas vacías de la derecha se quitan.
        ["Longbow", '30"', "3"],
    ]


def test_alinear_filas_hueco_en_medio_se_conserva():
    celdas = tabla_de_armas()[:9] + [celda("Longbow", NOMBRE, 32), celda("Volley Fire", REGLAS, 32)]

    assert alinear(celdas)[2] == ["Longbow", "", "", "", "Volley Fire"]


def test_alinear_filas_celda_que_cruza_varias_columnas():
    # Se queda en la columna más a la izquierda de las que pisa.
    celdas = tabla_de_armas() + [celda("Sling", NOMBRE, 43), celda("As user", (180, 255), 43)]

    assert alinear(celdas)[3] == ["Sling", "As user"]


# --- registro_tabla -------------------------------------------------------

def linea_de_tabla(*celdas):
    return {"celdas": list(celdas)}


def test_registro_tabla():
    celdas = tabla_de_armas()
    lineas = [linea_de_tabla(*celdas[:4]), linea_de_tabla(*celdas[4:9]), linea_de_tabla(*celdas[9:])]

    registro = registro_tabla([57.96, 1.04, 330.0, 32.0], lineas)

    assert registro["tipo"] == "tabla"
    assert registro["nivel"] is None
    assert registro["bbox"] == [58.0, 1.0, 330.0, 32.0]
    assert registro["texto"] == (
        " | R | S | AP | Special Rules\n"
        'Handgun | 24" | 4 | -1 | Armour Bane (1)\n'
        'Longbow | 30" | 3 | - | Volley Fire'
    )


def test_registro_tabla_quita_vinetas_y_separa_tohit():
    lineas = [
        linea_de_tabla(celda("•", (40, 44), 10), celda("ToHit", NOMBRE, 10), celda("4+", R, 10)),
        linea_de_tabla(celda("•", (40, 44), 21), celda("ToWound", NOMBRE, 21), celda("3+", R, 21)),
    ]

    assert registro_tabla([40, 1, 200, 21], lineas)["texto"] == "To Hit | 4+\nTo Wound | 3+"


# --- bloque_en_zona -------------------------------------------------------

def linea_en(x0, y0, x1, y1):
    return {"bbox": (x0, y0, x1, y1)}


ZONA = [50, 100, 300, 200]


def test_linea_en_zona_decide_el_centro():
    assert linea_en_zona(linea_en(60, 110, 200, 119), ZONA)
    # Empieza dentro, pero su centro queda a la derecha de la zona.
    assert not linea_en_zona(linea_en(250, 110, 500, 119), ZONA)
    # Justo encima de la zona, dentro de la holgura de 2 pt.
    assert linea_en_zona(linea_en(60, 90, 200, 107), ZONA)
    assert not linea_en_zona(linea_en(60, 80, 200, 89), ZONA)


def test_bloque_en_zona_barra_lateral_que_solo_roza():
    # El bloque mide todo el ancho y toca la tabla, pero sus líneas están debajo
    # ("The Old Alliance").
    barra = {"bbox": [50, 190, 510, 300], "lineas": [linea_en(50, 210, 510, 219), linea_en(50, 221, 510, 230)]}
    assert bloque_en_zona(barra, [ZONA]) is None


def test_bloque_en_zona_basta_la_mitad_de_las_lineas():
    mitad = {"lineas": [linea_en(60, 180, 200, 189), linea_en(60, 205, 200, 214)]}
    menos = {"lineas": [linea_en(60, 180, 200, 189), linea_en(60, 205, 200, 214), linea_en(60, 216, 200, 225)]}

    assert bloque_en_zona(mitad, [ZONA]) == 0
    assert bloque_en_zona(menos, [ZONA]) is None


def test_bloque_en_zona_devuelve_la_zona_que_le_corresponde():
    otra = [50, 400, 300, 500]
    bloque = {"lineas": [linea_en(60, 410, 200, 419)]}

    assert bloque_en_zona(bloque, [ZONA, otra]) == 1
    assert bloque_en_zona(bloque, [ZONA]) is None
