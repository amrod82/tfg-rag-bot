"""
Orden de lectura: ordenar_registros y detectar_columnas.

Página de 567 pt de ancho, como la del reglamento, con dos columnas de texto:
la izquierda de x = 57 a 276 y la derecha de x = 290 a 510.
"""
import random

from ingest.extract import detectar_columnas, ordenar_registros

ANCHO = 567
IZQ = (57, 276)
DER = (290, 510)
TODO = (57, 510)


def reg(nombre, columna, y0, alto=40, tipo="parrafo", largo=True):
    """
    Registro mínimo. `columna` es el tramo (x0, x1) que ocupa.

    Solo los párrafos largos (80 caracteres o más) sirven para detectar las
    columnas; con largo=False el texto se queda corto, como el de un título.
    """
    texto = nombre.ljust(100, ".") if largo else nombre
    return {"nombre": nombre, "tipo": tipo, "texto": texto, "bbox": [columna[0], y0, columna[1], y0 + alto]}


def orden(registros, **opciones):
    """Nombres de los registros en el orden que devuelve ordenar_registros."""
    # Se barajan para que el resultado no dependa del orden de entrada.
    barajados = registros[:]
    random.Random(0).shuffle(barajados)
    return [r["nombre"] for r in ordenar_registros(barajados, ANCHO, **opciones)]


def test_dos_columnas_izquierda_entera_antes_que_la_derecha():
    registros = [
        reg("izq1", IZQ, 100), reg("izq2", IZQ, 300),
        reg("der1", DER, 100), reg("der2", DER, 300),
    ]
    assert orden(registros) == ["izq1", "izq2", "der1", "der2"]


def test_titulo_corto_se_queda_en_su_columna():
    # Un subtítulo estrecho de la columna derecha, más alto que el texto de la izquierda.
    registros = [
        reg("izq1", IZQ, 150), reg("izq2", IZQ, 300),
        reg("titulo", (290, 380), 100, alto=12, tipo="encabezado", largo=False),
        reg("der1", DER, 120),
    ]
    assert orden(registros) == ["izq1", "izq2", "titulo", "der1"]


def test_bloque_ancho_corta_la_pagina_en_franjas():
    registros = [
        reg("titulo", TODO, 50, tipo="encabezado", largo=False),
        reg("izq1", IZQ, 100), reg("der1", DER, 100),
        reg("intro", TODO, 400),
        reg("izq2", IZQ, 450), reg("der2", DER, 450),
    ]
    assert orden(registros) == ["titulo", "izq1", "der1", "intro", "izq2", "der2"]


def test_lo_que_queda_por_encima_del_primer_bloque_ancho_va_antes():
    registros = [
        reg("arriba_der", DER, 20), reg("arriba_izq", IZQ, 20),
        reg("titulo", TODO, 100, tipo="encabezado", largo=False),
        reg("izq1", IZQ, 150), reg("der1", DER, 150),
    ]
    assert orden(registros) == ["arriba_izq", "arriba_der", "titulo", "izq1", "der1"]


def test_bloque_puente_estrecho_tambien_corta():
    # Un título centrado que ocupa el 35 % del ancho, pero pisa las dos columnas.
    registros = [
        reg("izq1", IZQ, 100), reg("der1", DER, 100),
        reg("puente", (200, 400), 300, alto=20, tipo="encabezado", largo=False),
        reg("izq2", IZQ, 350), reg("der2", DER, 350),
    ]
    assert orden(registros) == ["izq1", "der1", "puente", "izq2", "der2"]


def test_registros_con_el_mismo_bbox_conservan_su_orden():
    # Encabezado, capitular y párrafo de un mismo bloque comparten bbox.
    registros = [
        reg("titulo", IZQ, 100, tipo="encabezado"),
        reg("capitular", IZQ, 100, tipo="capitular"),
        reg("parrafo", IZQ, 100),
        reg("der1", DER, 100),
    ]
    # Sin barajar: el orden de entrada es precisamente lo que debe respetarse.
    assert [r["nombre"] for r in ordenar_registros(registros, ANCHO)] == ["titulo", "capitular", "parrafo", "der1"]


def test_bloque_fuera_de_las_columnas():
    # Notas al margen que no pisan ninguna columna.
    registros = [
        reg("izq1", IZQ, 100), reg("der1", DER, 100),
        reg("margen_izq", (10, 40), 100, largo=False),
        reg("margen_der", (520, 550), 100, largo=False),
    ]
    assert orden(registros) == ["margen_izq", "izq1", "der1", "margen_der"]


def test_pagina_sin_parrafos_largos_se_parte_por_la_mitad():
    # Sin columnas detectadas decide la mitad de la página.
    registros = [
        reg("izq1", IZQ, 100, largo=False), reg("izq2", IZQ, 300, largo=False),
        reg("der1", DER, 100, largo=False), reg("der2", DER, 300, largo=False),
    ]
    assert orden(registros) == ["izq1", "izq2", "der1", "der2"]


def test_una_columna_ordena_solo_de_arriba_abajo():
    registros = [
        reg("a", IZQ, 100), reg("b", DER, 200), reg("c", IZQ, 300), reg("d", TODO, 400),
    ]
    assert orden(registros, dos_columnas=False) == ["a", "b", "c", "d"]


def test_tres_columnas():
    c1, c2, c3 = (40, 190), (210, 360), (380, 530)
    registros = [
        reg("a1", c1, 100), reg("a2", c1, 300),
        reg("b1", c2, 100), reg("b2", c2, 300),
        reg("c1", c3, 100), reg("c2", c3, 300),
    ]
    assert orden(registros) == ["a1", "a2", "b1", "b2", "c1", "c2"]


# --- detectar_columnas ----------------------------------------------------

def test_detectar_columnas_dos_columnas():
    registros = [reg("izq", IZQ, 100), reg("der", DER, 100), reg("izq2", IZQ, 300)]
    assert detectar_columnas(registros, ANCHO) == [[57, 276], [290, 510]]


def test_detectar_columnas_amplia_con_parrafos_de_distinto_ancho():
    registros = [reg("corto", (57, 250), 100), reg("sangrado", (66, 276), 200), reg("der", DER, 100)]
    assert detectar_columnas(registros, ANCHO) == [[57, 276], [290, 510]]


def test_detectar_columnas_ignora_lo_que_no_es_parrafo_largo():
    registros = [
        reg("izq", IZQ, 100), reg("der", DER, 100),
        reg("titulo", (150, 400), 50, tipo="encabezado"),
        # Un texto corto al margen abriría una tercera columna.
        reg("corto", (520, 550), 300, largo=False),
        reg("ancho", TODO, 400),
    ]
    assert detectar_columnas(registros, ANCHO) == [[57, 276], [290, 510]]


def test_detectar_columnas_parrafo_puente_no_las_fusiona():
    # Un párrafo largo y estrecho que pisa las dos columnas se descarta.
    registros = [reg("izq", IZQ, 100), reg("der", DER, 100), reg("puente", (150, 400), 300)]
    assert detectar_columnas(registros, ANCHO) == [[57, 276], [290, 510]]


def test_detectar_columnas_pagina_sin_parrafos():
    assert detectar_columnas([reg("titulo", IZQ, 100, tipo="encabezado")], ANCHO) == []
