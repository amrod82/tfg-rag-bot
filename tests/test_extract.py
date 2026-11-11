from ingest.extract import nivel_linea, agrupar_filas, fusionar_zonas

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


def test_agrupar_filas_dos_filas():
    lineas = [
        linea("4", 210, 30.0),
        linea("S", 210, 10.0),
        linea("Handgun", 58, 30.0),
        linea("R", 180, 10.5),      # base medio punto distinta: misma fila
        linea('24"', 180, 30.0),
    ]
    assert agrupar_filas(lineas) == [
        ["R", "S"],
        ["Handgun", '24"', "4"],
    ]


def test_agrupar_filas_parrafo_normal():
    # Un párrafo: cada línea a una altura distinta, una celda por fila.
    lineas = [linea("uno", 58, 10), linea("dos", 58, 21), linea("tres", 58, 32)]
    assert agrupar_filas(lineas) == [["uno"], ["dos"], ["tres"]]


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