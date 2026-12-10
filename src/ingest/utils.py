"""
Funciones auxiliares de la ingesta, compartidas por explore.py, extract.py y resumen.py.

Son funciones pequeñas y sin estado, que no dependen del flujo de ningún paso:
registro de trazas, formato de los spans, texto, ficheros y geometría de rectángulos.
"""
import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ingest.config import LayoutConfig

import uuid

NS_TOW = uuid.uuid5(uuid.NAMESPACE_URL, "tfg-tow-rag")


# --- Trazas ---------------------------------------------------------------

def configurar_logging() -> None:
    """Formato común de las trazas. Si ya está configurado, no hace nada."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    # Los clientes HTTP de Qdrant (httpx) y de Hugging Face (httpx2) registran
    # cada petición en INFO.
    for nombre in ("httpx", "httpx2"):
        logging.getLogger(nombre).setLevel(logging.WARNING)


# --- Texto y formato de los spans -----------------------------------------

def normalizar(texto: str) -> str:
    """Sustituye números por '#' para agrupar cabeceras numéricas dinámicas."""
    return re.sub(r"\d+", "#", texto.strip().lower())


def es_negrita(span: Dict[str, Any], config: LayoutConfig) -> bool:
    return (bool(span["flags"] & config.negrita_flag) or "bold" in span["font"].lower()
        or span["font"] in config.fuentes_titulo)


def es_cursiva(span: Dict[str, Any], config: LayoutConfig) -> bool:
    return bool(span["flags"] & config.cursiva_flag) or "italic" in span["font"].lower()


# --- Ficheros -------------------------------------------------------------

def calcular_sha256(ruta: Path) -> str:
    """Huella del PDF, leída por bloques de 1 MiB para no cargarlo entero en memoria."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


# --- Geometría ------------------------------------------------------------

def contar_bloques(bloques_x0: List[Tuple[float, float]]) -> Tuple[int, int, int]:
    """Bloques estrechos a la izquierda, a la derecha y bloques a todo el ancho."""
    estrechos = [x0 for x0, ancho in bloques_x0 if ancho < 0.55]
    izq = sum(1 for x0 in estrechos if x0 < 0.45)
    return izq, len(estrechos) - izq, len(bloques_x0) - len(estrechos)


def se_tocan(a: List[float], b: List[float], margen: float = 6.0) -> bool:
    """True si los rectángulos [x0, y0, x1, y1] se solapan, con un margen vertical."""
    horizontal = a[0] < b[2] and b[0] < a[2]
    vertical = a[1] - margen < b[3] and b[1] - margen < a[3]
    return horizontal and vertical


def fusionar_zonas(zonas: List[List[float]], margen: float = 6.0) -> List[List[float]]:
    """Une los rectángulos que se tocan hasta que no queda ninguna pareja por unir."""
    zonas = [list(z) for z in zonas]      # copia, para no modificar la lista recibida
    cambio = True

    while cambio:
        cambio = False
        for i in range(len(zonas)):
            for j in range(i + 1, len(zonas)):
                if se_tocan(zonas[i], zonas[j], margen):
                    zonas[i] = [min(zonas[i][0], zonas[j][0]),
                        min(zonas[i][1], zonas[j][1]),
                        max(zonas[i][2], zonas[j][2]),
                        max(zonas[i][3], zonas[j][3])]
                    zonas.pop(j)
                    cambio = True
                    break
            if cambio:
                break

    return zonas


def solape(tramo: Tuple[float, float], columna: List[float]) -> float:
    """Puntos de solape horizontal entre dos tramos (x0, x1). Negativo si no se tocan."""
    return min(tramo[1], columna[1]) - max(tramo[0], columna[0])


def linea_en_zona(linea: Dict[str, Any], zona: List[float], holgura: float = 2.0) -> bool:
    """True si el centro de la línea cae dentro de la zona [x0, y0, x1, y1]."""
    x0, y0, x1, y1 = linea["bbox"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    return (zona[0] - holgura <= cx <= zona[2] + holgura
            and zona[1] - holgura <= cy <= zona[3] + holgura)


def bloque_en_zona(bloque: Dict[str, Any], zonas: List[List[float]]) -> Optional[int]:
    """
    Índice de la zona de tabla a la que pertenece el bloque, o None si a ninguna.

    Un bloque pertenece a una zona si al menos la mitad de sus líneas tienen el
    centro dentro. No basta con que los rectángulos se toquen: el bloque de una
    barra lateral puede medir todo el ancho de la página y rozar una tabla sin
    tener ninguna línea en ella (PDF 215, "The Old Alliance").

    Args:
        bloque (Dict[str, Any]): Bloque de extraer_bloques, con "lineas".
        zonas (List[List[float]]): Zonas de tabla de la página.
    """
    lineas = bloque["lineas"]

    for i, zona in enumerate(zonas):
        dentro = sum(1 for linea in lineas if linea_en_zona(linea, zona))
        if dentro * 2 >= len(lineas):
            return i

    return None


# --- ID para los fragmenos que se almacenaran en la base de datos vectorial
def id_fragmento(f: Dict[str, Any]) -> str:
    clave = "|".join([f["documento"], f["version"], f["seccion_txt"], f["texto"]])
    return str(uuid.uuid5(NS_TOW, clave))