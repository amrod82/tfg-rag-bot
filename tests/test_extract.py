from ingest.extract import (
    actualizar_ruta, agrupar_filas, clasificar_bloque, fusionar_zonas, limpiar_texto,
    marcar_citas, nivel_linea, unir_capitulares, unir_titulos_partidos,
)

NIVELES = {24.0: 1, 12.0: 2, 10.0: 3}

def test_nivel_linea():
    n = {24.0: 1, 12.0: 2, 10.0: 3}
    assert nivel_linea({"tamano": 24.0, "negrita": True}, n) == 1    # MODEL PROFILES
    assert nivel_linea({"tamano": 10.0, "negrita": True}, n) == 3    # Roll To Wound
    assert nivel_linea({"tamano": 9.0, "negrita": True}, n) is None  # Rolls of a Natural 1:
    assert nivel_linea({"tamano": 10.0, "negrita": False}, n) is None
    assert nivel_linea({"tamano": 26.0, "negrita": False}, n) is None  # capitular


def linea(texto, x0, base):
    """Línea mínima: solo importan el texto, x0 y la base (y1)."""
    return {"texto": texto, "bbox": (x0, base - 9, x0 + 20, base)}


def textos(filas):
    """Texto de cada elemento de las filas de agrupar_filas."""
    return [[elemento["texto"] for elemento in fila] for fila in filas]


def test_agrupar_filas_dos_filas():
    lineas = [
        linea("4", 210, 30.0),
        linea("S", 210, 10.0),
        linea("Handgun", 58, 30.0),
        linea("R", 180, 10.5),      # base medio punto distinta: misma fila
        linea('24"', 180, 30.0),
    ]
    assert textos(agrupar_filas(lineas)) == [
        ["R", "S"],
        ["Handgun", '24"', "4"],
    ]


def test_agrupar_filas_parrafo_normal():
    # Un párrafo: cada línea a una altura distinta, una celda por fila.
    lineas = [linea("uno", 58, 10), linea("dos", 58, 21), linea("tres", 58, 32)]
    assert textos(agrupar_filas(lineas)) == [["uno"], ["dos"], ["tres"]]


def test_agrupar_filas_vacio():
    assert agrupar_filas([]) == []


def test_fusionar_zonas_cercanas():
    # Las dos primeras están a 2 pt en vertical: se funden. La tercera queda lejos.
    zonas = [[0, 0, 100, 10], [0, 12, 100, 20], [0, 200, 100, 210]]
    assert sorted(fusionar_zonas(zonas)) == [[0, 0, 100, 20], [0, 200, 100, 210]]


def test_fusionar_zonas_en_cadena():
    # La primera y la segunda no se tocan (14 pt), pero la tercera las une.
    zonas = [[0, 0, 100, 10], [0, 24, 100, 30], [0, 12, 100, 20]]
    assert fusionar_zonas(zonas) == [[0, 0, 100, 30]]


def test_fusionar_zonas_lado_a_lado():
    # Misma altura pero en columnas distintas: no se solapan en horizontal.
    zonas = [[0, 0, 100, 50], [150, 0, 250, 50]]
    assert sorted(fusionar_zonas(zonas)) == [[0, 0, 100, 50], [150, 0, 250, 50]]


def test_fusionar_zonas_contenida():
    # Una zona dentro de otra, como el bloque de datos dentro de la tabla de find_tables.
    zonas = [[50, 50, 300, 200], [60, 100, 290, 120]]
    assert fusionar_zonas(zonas) == [[50, 50, 300, 200]]


def test_fusionar_zonas_no_modifica_la_entrada():
    zonas = [[0, 0, 100, 10], [0, 12, 100, 20]]
    fusionar_zonas(zonas)
    assert zonas == [[0, 0, 100, 10], [0, 12, 100, 20]]


def test_fusionar_zonas_vacia():
    assert fusionar_zonas([]) == []


# --- clasificar_bloque ----------------------------------------------------

def ln(texto, tamano=9.0, negrita=False, cursiva=False, fuente="BriosoPro-Regular"):
    """Línea de un bloque tal como la entrega extraer_bloques."""
    return {"texto": texto, "tamano": tamano, "negrita": negrita, "cursiva": cursiva, "fuente": fuente}


def bloque(*lineas):
    return {"bbox": [56.7, 100.0, 276.0, 200.0], "lineas": list(lineas)}


def resumen(registros):
    """(tipo, nivel, texto) de cada registro, que es lo que se compara."""
    return [(r["tipo"], r["nivel"], r["texto"]) for r in registros]


def test_clasificar_bloque_titulo_capitular_y_parrafo():
    # PyMuPDF agrupa en un solo bloque el título, la capitular y el párrafo.
    registros = clasificar_bloque(bloque(
        ln("MODEL PROFILES", 24.0, negrita=True),
        ln("T", 26.0, fuente="Cabazon"),
        ln("he models are"),
        ln("described by profiles."),
    ), NIVELES)

    assert resumen(registros) == [
        ("encabezado", 1, "MODEL PROFILES"),
        ("capitular", None, "T"),
        ("parrafo", None, "he models are\ndescribed by profiles."),
    ]
    # Los tres comparten el bbox del bloque: de ello depende ordenar_registros.
    assert all(r["bbox"] == [56.7, 100.0, 276.0, 200.0] for r in registros)


def test_clasificar_bloque_titulo_en_varias_lineas():
    registros = clasificar_bloque(bloque(
        ln("OVERVIEW", 24.0, negrita=True),
        ln("OF THE GAME", 24.0, negrita=True),
        ln("Texto."),
    ), NIVELES)

    assert resumen(registros) == [
        ("encabezado", 1, "OVERVIEW OF THE GAME"),
        ("parrafo", None, "Texto."),
    ]


def test_clasificar_bloque_dos_titulos_de_distinto_nivel():
    # Solo las líneas iniciales del mismo nivel forman el encabezado.
    registros = clasificar_bloque(bloque(
        ln("Measurement", 12.0, negrita=True),
        ln("Pre-measuring", 10.0, negrita=True),
        ln("Texto."),
    ), NIVELES)

    assert resumen(registros) == [
        ("encabezado", 2, "Measurement"),
        ("parrafo", None, "Pre-measuring\nTexto."),
    ]


def test_clasificar_bloque_negrita_de_cuerpo_no_es_titulo():
    registros = clasificar_bloque(bloque(
        ln("Rolls of a Natural 1:", 9.0, negrita=True),
        ln("always fail."),
    ), NIVELES)

    assert resumen(registros) == [("parrafo", None, "Rolls of a Natural 1:\nalways fail.")]
    assert registros[0]["negrita_inicial"] is True


def test_clasificar_bloque_titulo_en_medio_no_parte_el_parrafo():
    registros = clasificar_bloque(bloque(
        ln("Texto anterior."),
        ln("Dice", 12.0, negrita=True),
    ), NIVELES)

    assert resumen(registros) == [("parrafo", None, "Texto anterior.\nDice")]


def test_clasificar_bloque_solo_titulo():
    registros = clasificar_bloque(bloque(ln("Dice", 12.0, negrita=True)), NIVELES)
    assert resumen(registros) == [("encabezado", 2, "Dice")]


def test_clasificar_bloque_cursiva_solo_si_lo_son_todas_las_lineas():
    todo = clasificar_bloque(bloque(ln("– Autor,", cursiva=True), ln("cronista", cursiva=True)), NIVELES)
    parte = clasificar_bloque(bloque(ln("Una palabra", cursiva=True), ln("normal")), NIVELES)

    assert todo[0]["cursiva"] is True
    assert parte[0]["cursiva"] is False


def test_clasificar_bloque_puntos_de_relleno_del_titulo():
    registros = clasificar_bloque(bloque(ln("Dwarf Warriors ........ 5 points", 12.0, negrita=True)), NIVELES)
    assert registros[0]["texto"] == "Dwarf Warriors – 5 points"


def test_clasificar_bloque_separa_tohit():
    # El PDF trae "ToHit" y "ToWound" sin espacio.
    registros = clasificar_bloque(bloque(ln("a ToHit roll and a ToWound roll")), NIVELES)
    assert registros[0]["texto"] == "a To Hit roll and a To Wound roll"


# --- limpiar_texto --------------------------------------------------------

def test_limpiar_texto_une_las_lineas_con_un_espacio():
    assert limpiar_texto("The  models are\ndescribed by\nprofiles.") == "The models are described by profiles."


def test_limpiar_texto_conserva_el_guion_de_palabra_compuesta():
    assert limpiar_texto("in the Shooting sub-\nphase of the turn") == "in the Shooting sub-phase of the turn"


def test_limpiar_texto_no_pega_un_guion_suelto():
    # Una celda "-" o un modificador "-1" no son guiones de fin de línea.
    assert limpiar_texto("Handgun\n-\nArmour Bane") == "Handgun - Armour Bane"
    assert limpiar_texto("a modifier of 2-\n3 points") == "a modifier of 2- 3 points"


def test_limpiar_texto_lista_con_introduccion():
    texto = "A unit can:\n•\nMove and\nshoot.\n•\nCharge."
    assert limpiar_texto(texto) == "A unit can:\n• Move and shoot.\n• Charge."


def test_limpiar_texto_lista_sin_introduccion():
    assert limpiar_texto("•\nUno\n•\nDos") == "• Uno\n• Dos"


# --- actualizar_ruta ------------------------------------------------------

def enc(nivel, texto):
    return {"tipo": "encabezado", "nivel": nivel, "texto": texto}


def par(texto, **extra):
    return {"tipo": "parrafo", "nivel": None, "texto": texto, "cursiva": False, "negrita_inicial": False, **extra}


def test_actualizar_ruta_baja_y_sube_de_nivel():
    ruta = {}
    assert actualizar_ruta(ruta, enc(1, "GENERAL PRINCIPLES")) == ["GENERAL PRINCIPLES"]
    assert actualizar_ruta(ruta, enc(2, "Measurement")) == ["GENERAL PRINCIPLES", "Measurement"]
    assert actualizar_ruta(ruta, enc(3, "Pre-measuring")) == ["GENERAL PRINCIPLES", "Measurement", "Pre-measuring"]

    # Un párrafo hereda la ruta sin cambiarla.
    assert actualizar_ruta(ruta, par("Texto.")) == ["GENERAL PRINCIPLES", "Measurement", "Pre-measuring"]

    # Un nivel 2 nuevo sustituye al anterior y borra el nivel 3.
    assert actualizar_ruta(ruta, enc(2, "Dice")) == ["GENERAL PRINCIPLES", "Dice"]

    # Un nivel 1 nuevo borra todo lo que colgaba del anterior.
    assert actualizar_ruta(ruta, enc(1, "MODEL PROFILES")) == ["MODEL PROFILES"]


def test_actualizar_ruta_salto_de_nivel():
    # Un nivel 3 directamente bajo un nivel 1, sin nivel 2 intermedio.
    ruta = {}
    actualizar_ruta(ruta, enc(1, "THE PSYCHOLOGY OF WAR"))
    assert actualizar_ruta(ruta, enc(3, "No Need For Hysterics")) == ["THE PSYCHOLOGY OF WAR", "No Need For Hysterics"]
    assert actualizar_ruta(ruta, enc(2, "Panic Tests")) == ["THE PSYCHOLOGY OF WAR", "Panic Tests"]


def test_actualizar_ruta_antes_del_primer_titulo():
    assert actualizar_ruta({}, par("THE RULES")) == []


# --- marcar_citas ---------------------------------------------------------

def tipos(registros):
    return [r["tipo"] for r in registros]


def test_marcar_citas_cita_y_autor():
    registros = [
        par("Texto anterior."),
        par("“The dead do not rest.”"),
        par("– Autor, cronista", cursiva=True),
        par("Texto posterior."),
    ]
    assert tipos(marcar_citas(registros)) == ["parrafo", "cita", "cita", "parrafo"]


def test_marcar_citas_regla_entrecomillada_en_negrita():
    # "“We’re Not Paid to Fight”: ..." es una regla, aunque le siga un texto en cursiva.
    registros = [
        par("“We’re Not Paid to Fight”: this unit...", negrita_inicial=True),
        par("Nota en cursiva.", cursiva=True),
    ]
    assert tipos(marcar_citas(registros)) == ["parrafo", "parrafo"]


def test_marcar_citas_sin_autor_en_cursiva():
    registros = [par("“Charge!” is declared first."), par("Texto normal.")]
    assert tipos(marcar_citas(registros)) == ["parrafo", "parrafo"]


def test_marcar_citas_cursiva_sin_comillas_delante():
    registros = [par("Texto normal."), par("Nota en cursiva.", cursiva=True)]
    assert tipos(marcar_citas(registros)) == ["parrafo", "parrafo"]


def test_marcar_citas_autor_en_dos_parrafos():
    registros = [
        par("“The dead do not rest.”"),
        par("– Autor,", cursiva=True),
        par("cronista de Altdorf", cursiva=True),
        par("Texto posterior."),
    ]
    assert tipos(marcar_citas(registros)) == ["cita", "cita", "cita", "parrafo"]


# --- unir_capitulares -----------------------------------------------------

def cap(texto):
    return {"tipo": "capitular", "nivel": None, "texto": texto}


def test_unir_capitulares_la_pega_al_parrafo_siguiente():
    registros = unir_capitulares([enc(1, "WAR MACHINES"), cap("W"), par("ar machines are...")])
    assert resumen(registros) == [
        ("encabezado", 1, "WAR MACHINES"),
        ("parrafo", None, "War machines are..."),
    ]


def test_unir_capitulares_sin_parrafo_detras_se_conserva():
    # No se pierde texto: la capitular queda como registro propio.
    registros = unir_capitulares([cap("W"), enc(2, "Dice"), par("Texto."), cap("T")])
    assert tipos(registros) == ["capitular", "encabezado", "parrafo", "capitular"]


# --- unir_titulos_partidos ------------------------------------------------

def test_unir_titulos_partidos_titulo_y_subtitulo():
    registros = unir_titulos_partidos([
        enc(1, "THE PLAIN OF L’ANGUILLE"),
        enc(1, "– OPEN BATTLE –"),
        par("Texto."),
    ])
    assert resumen(registros) == [
        ("encabezado", 1, "THE PLAIN OF L’ANGUILLE – OPEN BATTLE –"),
        ("parrafo", None, "Texto."),
    ]


def test_unir_titulos_partidos_solo_une_el_nivel_1():
    registros = unir_titulos_partidos([enc(2, "Measurement"), enc(2, "Dice"), enc(1, "A"), enc(2, "B")])
    assert [r["texto"] for r in registros] == ["Measurement", "Dice", "A", "B"]


def test_unir_titulos_partidos_no_une_si_hay_texto_entre_medias():
    registros = unir_titulos_partidos([enc(1, "A"), par("Texto."), enc(1, "B")])
    assert [r["texto"] for r in registros] == ["A", "Texto.", "B"]
