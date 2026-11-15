"""
Comprobaciones sobre los documentos completos (lentas: unos dos minutos).

Vuelven a extraer cada PDF de data/pdf con el código actual, en un directorio
temporal, y comprueban tres cosas: que no falta ni sobra texto, que los
registros cumplen las reglas que debe cumplir cualquier salida y que los
marcadores del PDF aparecen como encabezados.

No se ejecutan por defecto. Para lanzarlas:

    pytest -m lento

Los PDF tienen copyright y no están en el repositorio: si data/pdf está vacío,
no se ejecuta ninguna.
"""
import json
import re
import unicodedata

import pytest

from ingest.config import LayoutConfig, cargar_config, ruta_raiz
from ingest.extract import procesar_pdf
from ingest.verify import verificar_pdf

pytestmark = pytest.mark.lento

PDFS = sorted((ruta_raiz() / "data/pdf").glob("*.pdf"))

TIPOS = {"encabezado", "parrafo", "cita", "tabla"}

# Marcadores que hoy no salen como un encabezado con el mismo texto, por
# (página del PDF, título). Al arreglar uno hay que quitarlo de aquí: el test
# falla tanto si aparece uno nuevo como si alguno de estos deja de fallar.
MARCADORES_CONOCIDOS = {
    "Forces of Fantasy.pdf": {
        (5, "Forces Of Fantasy"): "no encontrado",
        (20, "Infantry"): "parcial",             # "Infantry Dwarf Warriors": dos títulos unidos
        (40, "Special Rules"): "parcial",        # Lleva delante el nombre del ejército
        (108, "Special Rules"): "parcial",
        (146, "Special Rules"): "parcial",
        (182, "Magic Items"): "parcial",
        (185, "Special Rules"): "parcial",
    },
    "Ravening Hordes.pdf": {
        (5, "Ravening Hordes"): "otro tipo",
        (46, "Special Rules"): "parcial",
        (82, "Special Rules"): "parcial",
        (116, "Special Rules"): "parcial",
        (154, "Special Rules"): "parcial",
    },
    "Warhammer The Old World - Rulebook.pdf": {
        (91, "The Rules"): "otro tipo",          # Portadilla: sale como párrafo
        (115, "Core Rules"): "otro tipo",        # Portadilla: sale como párrafo
        (165, "Advanced Rules"): "otro tipo",
        (288, "Pitched Battle Scenarios"): "otro tipo",
        (289, "The Plain of L’Anguille"): "parcial",        # Título unido a su subtítulo
        (291, "The Doom of Odo Todmeyer III"): "parcial",
        (293, "The Battle of Pine Crags"): "parcial",
        (295, "The Drakwald Forest Incident"): "parcial",
        (297, "The Battle of Gisoreux Gap"): "parcial",
        (299, "The Lonely Tower"): "parcial",
        (308, "Example Narrative Scenarios"): "no encontrado",
    },
}

# Páginas del PDF con caracteres ilegibles conocidos. Misma regla que arriba.
ILEGIBLES_CONOCIDOS = {
    # Los puntos de relleno de las listas de opciones salen como U+0008 y U+FFFD.
    "Ravening Hordes - FAQ y Erratas.pdf": {8, 9},
    # Tabuladores dentro del texto.
    "Warhammer The Old World - FAQ y Erratas.pdf": {4, 6},
}


@pytest.fixture(scope="session", params=PDFS, ids=lambda ruta: ruta.stem)
def documento(request, tmp_path_factory):
    """Extrae un PDF con el código actual y lo verifica. Una sola vez por PDF."""
    ruta = request.param
    try:
        config = cargar_config(ruta)
    except FileNotFoundError:
        pytest.skip(f"{ruta.name} no tiene configuración: ejecuta python -m ingest.explore")

    salida = tmp_path_factory.mktemp("bloques")
    procesar_pdf(ruta, salida, LayoutConfig())
    ruta_jsonl = salida / f"{ruta.stem}.jsonl"

    with open(ruta_jsonl, encoding="utf-8") as f:
        registros = [json.loads(linea) for linea in f]

    return {
        "pdf": ruta.name,
        "config": config,
        "registros": registros,
        "verificacion": verificar_pdf(ruta, ruta_jsonl),
    }


def donde(registro):
    """Localización de un registro para los mensajes de error."""
    return f"pág. {registro['pagina_pdf']}, orden {registro['orden']}: {registro['texto'][:60]!r}"


def es_ilegible(caracter):
    """Carácter de sustitución, de control o sin asignar. El salto de línea no cuenta."""
    if caracter == "\n":
        return False
    return caracter == "�" or unicodedata.category(caracter) in ("Cc", "Co", "Cn")


# --- Texto ----------------------------------------------------------------

def test_no_falta_ni_sobra_texto(documento):
    paginas = [
        f"pág. {p['pagina']}: faltan {p['ejemplos_perdidas']}, sobran {p['ejemplos_sobrantes']}"
        for p in documento["verificacion"]["paginas"]
        if p["perdidas"] or p["sobrantes"]
    ]
    assert not paginas, "\n".join(paginas)


def test_sin_caracteres_ilegibles(documento):
    paginas = {
        r["pagina_pdf"] for r in documento["registros"]
        if any(es_ilegible(c) for c in r["texto"])
    }
    conocidas = ILEGIBLES_CONOCIDOS.get(documento["pdf"], set())

    assert paginas - conocidas == set(), "páginas nuevas con caracteres ilegibles"
    assert conocidas - paginas == set(), "ya no fallan: quítalas de ILEGIBLES_CONOCIDOS"


# --- Registros ------------------------------------------------------------

def test_orden_consecutivo_y_paginas_en_rango(documento):
    registros = documento["registros"]
    config = documento["config"]
    inicio, fin = config.get("paginas_incluidas", [1, None])
    desfase = config.get("desfase_pagina_impresa", 0)

    assert registros, "el documento no ha dado ningún registro"
    assert [r["orden"] for r in registros] == list(range(len(registros)))

    paginas = [r["pagina_pdf"] for r in registros]
    assert paginas == sorted(paginas), "los registros no van por páginas crecientes"
    assert paginas[0] >= inicio
    assert fin is None or paginas[-1] <= fin
    assert all(r["pagina_impresa"] == r["pagina_pdf"] + desfase for r in registros)


def test_tipos_y_niveles(documento):
    # Una capitular que llega hasta aquí no encontró su párrafo.
    malos = [donde(r) for r in documento["registros"] if r["tipo"] not in TIPOS]
    assert not malos, "\n".join(malos)

    # Tienen nivel los encabezados y solo ellos.
    malos = [donde(r) for r in documento["registros"]
             if (r["tipo"] == "encabezado") != isinstance(r["nivel"], int)]
    assert not malos, "\n".join(malos)


def test_ningun_registro_vacio(documento):
    malos = [donde(r) for r in documento["registros"] if not r["texto"].strip()]
    assert not malos, "\n".join(malos)


def test_parrafos_sin_saltos_de_maqueta(documento):
    # En un párrafo limpio el único salto de línea admitido es el que abre una viñeta.
    malos = [donde(r) for r in documento["registros"]
             if r["tipo"] in ("parrafo", "cita")
             and (re.search(r"\n(?!• )", r["texto"]) or "  " in r["texto"] or r["texto"] != r["texto"].strip())]
    assert not malos, "\n".join(malos)


def test_ruta_de_secciones(documento):
    ruta_anterior = []

    for r in documento["registros"]:
        if r["tipo"] == "encabezado":
            # Un encabezado es el último elemento de su propia ruta.
            assert r["ruta"] and r["ruta"][-1] == r["texto"], donde(r)
        else:
            # Lo demás hereda la ruta tal como la dejó el registro anterior.
            assert r["ruta"] == ruta_anterior, donde(r)
        ruta_anterior = r["ruta"]


# --- Marcadores -----------------------------------------------------------

def test_marcadores_son_encabezados(documento):
    encontrados = {
        (m["pagina"], m["titulo"]): m["estado"]
        for m in documento["verificacion"]["marcadores"]
        if m["estado"] != "exacto"
    }
    conocidos = MARCADORES_CONOCIDOS.get(documento["pdf"], {})

    nuevos = {clave: estado for clave, estado in encontrados.items() if conocidos.get(clave) != estado}
    arreglados = {clave: estado for clave, estado in conocidos.items() if clave not in encontrados}

    assert not nuevos, f"marcadores que han dejado de salir como encabezado: {nuevos}"
    assert not arreglados, f"ya salen bien: quítalos de MARCADORES_CONOCIDOS: {arreglados}"
