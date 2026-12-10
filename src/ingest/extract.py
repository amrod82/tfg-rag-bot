"""
Extracción del texto de los PDF en orden de lectura (T6, paso 2).
 
Para cada PDF de data/pdf lee su configuración (config/corpus/<corpus>/ingest/<pdf>.yaml, generada
por explore.py) y escribe data/bloques/<pdf>.jsonl con un registro por línea:
encabezados, párrafos y citas, ya limpios y ordenados.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, List, Tuple
import re 
import pymupdf
from dataclasses import replace

from ingest.config import LayoutConfig, ruta_raiz, cargar_config
from ingest.utils import bloque_en_zona, configurar_logging, es_cursiva, es_negrita, fusionar_zonas, solape
from ingest.corpus import ruta_datos
 
configurar_logging()
logger = logging.getLogger(__name__)

# Relleno de las listas de opciones: "\x08" seguido de glifos sin traducir (U+FFFD).
RELLENO = re.compile(r"\s*\x08[\ufffd\s]*")
# Puntos guía entre una opción y su coste ("Great weapon........+4 points").
PUNTOS = re.compile(r"\s*\.{4,}\s*")

 
def nivel_linea(linea: Dict[str, Any], niveles: Dict[float, int]) -> Optional[int]:
    """
    Nivel de encabezado de una línea, o None si es texto normal.
 
    Una línea es encabezado solo si va en negrita y su tamaño está en el mapa de
    niveles. Así, un término resaltado en negrita de 9 pt, como "Rolls of a Natural 1:",
    no se confunde con un título.
 
    Args:
        linea (Dict[str, Any]): Línea con, al menos, "tamano" y "negrita".
        niveles (Dict[float, int]): Mapa tamaño en puntos -> nivel (24.0 -> 1, ...).
    """
    tamano = linea.get("tamano")
    if tamano is None or not linea.get("negrita", False):
        return None

    # dict.get devuelve None si el tamaño no corresponde a ningún nivel.
    return niveles.get(tamano)
 
 
def marcar_citas(registros_pagina: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Marca como "cita" las citas de ambientación y su autor.
 
    Regla: un párrafo que empieza por comillas, '“', y cuya primera línea no va en
    negrita, seguido de un párrafo entero en cursiva, es decir, el autor. 
    La condición de la negrita evita marcar reglas cuyo nombre va entrecomillado,
    como "“We’re Not Paid to Fight”: ...".
 
    Los registros deben venir ya en orden de lectura, porque la regla mira cada
    registro junto con el siguiente. Modifica la lista recibida.
 
    Args:
        registros_pagina (List[Dict[str, Any]]): Registros de una página.
    """
    # zip(lista, lista[1:]) recorre las parejas de registros consecutivos.
    for actual, siguiente in zip(registros_pagina, registros_pagina[1:]):
        if (actual["tipo"] == "parrafo" and actual["texto"].startswith("“")
            and not actual["negrita_inicial"]
            and siguiente["tipo"] == "parrafo" and siguiente["cursiva"]
            or actual["tipo"] == "cita" and siguiente["tipo"] == "parrafo" and siguiente["cursiva"]):
 
            actual["tipo"] = siguiente["tipo"] = "cita"
            logger.debug(f"Marcando cita: {actual['texto'][:30]}... y {siguiente['texto'][:30]}...")
 
    return registros_pagina


def unir_titulos_partidos(registros_pagina: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Une los títulos de capítulo que el PDF trae partidos en dos bloques.

    En los escenarios, el título y su subtítulo son dos encabezados de nivel 1
    seguidos ("THE PLAIN OF L’ANGUILLE" y "– OPEN BATTLE –"). Sin unirlos, el
    segundo sustituiría al primero en la ruta de secciones. El texto del segundo
    se añade al primero y su registro se elimina.

    Los registros deben venir ya en orden de lectura.

    Args:
        registros_pagina (List[Dict[str, Any]]): Registros de una página.

    Returns:
        List[Dict[str, Any]]: Lista nueva, sin los encabezados absorbidos.
    """
    resultado: List[Dict[str, Any]] = []

    for reg in registros_pagina:
        # Se mira hacia atrás, hacia el último registro ya guardado.
        anterior = resultado[-1] if resultado else None

        if (anterior is not None
            and anterior["tipo"] == "encabezado" and anterior["nivel"] == 1
            and reg["tipo"] == "encabezado" and reg["nivel"] == 1):

            anterior["texto"] += " " + reg["texto"]
            logger.debug("Título unido: %s", anterior["texto"])
        else:
            resultado.append(reg)

    return resultado


def unir_capitulares(registros_pagina: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Une las capitulares con su párrafo, para que no queden como registros separados.
    La capitular es la primera letra de un párrafo, con fuente Cabazon. Se pega al
    párrafo siguiente y se elimina el registro de la capitular.
 
    Args:
        registros_pagina (List[Dict[str, Any]]): Registros de una página.
    """
    resultado = []
    i = 0
    while i < len(registros_pagina):
        reg = registros_pagina[i]
        siguiente = registros_pagina[i + 1] if i + 1 < len(registros_pagina) else None

        if reg["tipo"] == "capitular" and siguiente and siguiente["tipo"] == "parrafo":
            siguiente["texto"] = reg["texto"] + siguiente["texto"]
        else:
            if reg["tipo"] == "capitular":
                logger.warning("Capitular sin párrafo: %s", reg["texto"])
            resultado.append(reg)
            
        i += 1
    return resultado

 
def procesar_pdf(ruta: Path, output_dir: Path, layout_config: LayoutConfig) -> None:
    """
    Procesa un archivo PDF y guarda los bloques de texto en el directorio de salida.
 
    Por cada página: extrae los bloques, descarta los que caen en una tabla, los
    clasifica, los ordena en orden de lectura y marca las citas. Después escribe
    un registro JSON por línea.
 
    Args:
        ruta (Path): Ruta del archivo PDF a procesar.
        output_dir (Path): Directorio donde se guardarán los bloques de texto.
        layout_config (LayoutConfig): Parámetros para detectar negrita y cursiva.
    """
    config = cargar_config(ruta)

    # Hay editoriales que distinguen los títulos por la fuente y no por la negrita.
    layout_config = replace(layout_config, fuentes_titulo=tuple(config.get("fuentes_titulo", ())))
 
    # El YAML guarda nivel -> tamaño ({1: 24.0, 2: 12.0, 3: 10.0}). Aquí hace falta
    # al revés, tamaño -> nivel, porque lo que se conoce de cada línea es su tamaño.
    # Un nivel anulado en un override (valor null) se ignora.
    niveles = {float(tam): int(nivel)
        for nivel, tam in config.get("encabezados_pt", {}).items()
        if tam is not None}
 
    output_dir.mkdir(parents=True, exist_ok=True)
    destino = output_dir / f"{ruta.stem}.jsonl"
 
    with pymupdf.open(ruta) as doc, open(destino, "w", encoding="utf-8") as f:
        # Rango de páginas del PDF (empezando en 1) fijado por el explorador.
        inicio, fin = config.get("paginas_incluidas", [1, None])
        fin = fin or len(doc)
        orden = 0  # Posición del registro en todo el documento, no en la página.
        saltadas = 0 # Páginas excluidas saltadas
        ruta_actual: Dict[int, str] = {}

        # Obtenemos las paginas excluidas
        excluidas = config.get("paginas_excluidas", [])

        for pagina in doc.pages(inicio - 1, fin):
            # Obtenemos el número de la página impreso en el pdf para comprobar si debemos excluir
            # la página
            n_pagina_impresa = pagina.number + 1 + config.get("desfase_pagina_impresa", 0)
            if any(a <= n_pagina_impresa <= b for a, b in excluidas):
                saltadas += 1
                continue

            # Extraer todos los bloques de la página en una lista.
            bloques = list(extraer_bloques(pagina, layout_config, config.get("banda_pie_pt")))

            # Zonas ocupadas por tablas. Su contenido sale como números sueltos.
            zonas = [list(t.bbox) for t in pagina.find_tables().tables]
            zonas += [bloque["bbox"] for bloque in bloques if es_tabla(bloque["lineas"], niveles)]
            zonas = fusionar_zonas(zonas)
 
            # Se acumula la página entera antes de escribir. A continuación, se ordena
            # y marcan las citas. Se necesitan ver todos los registros de la página a la vez.
            lineas_zona: List[List[Dict[str, Any]]] = [[] for _ in zonas]
            registros_pagina = []

            for bloque in bloques:
                # No basta con que el bloque roce la zona: debe tener dentro la mitad de sus líneas.
                indice = bloque_en_zona(bloque, zonas)
                if indice is None:
                    registros_pagina.extend(clasificar_bloque(bloque, niveles))
                else:
                    lineas_zona[indice].extend(bloque["lineas"])

            # 4. Un registro por zona.
            for zona, lineas in zip(zonas, lineas_zona):
                if lineas:
                    registros_pagina.append(registro_tabla(zona, lineas))
 
            # Primero se ordena y después se marcan. La cita y su autor tienen que
            # quedar contiguos para que la regla los encuentre.
            registros_pagina = ordenar_registros(registros_pagina, pagina.rect.width, config.get("dos_columnas", True))

            # Unir capitulares con su párrafo y unir titulos separados
            registros_pagina = unir_capitulares(registros_pagina)
            registros_pagina = unir_titulos_partidos(registros_pagina)

            marcar_citas(registros_pagina)
 
            for reg in registros_pagina:
                if reg["tipo"] in ("parrafo", "cita"):
                    reg["texto"] = limpiar_texto(reg["texto"])

                reg["ruta"] = actualizar_ruta(ruta_actual, reg)

                registro = {
                    "pdf": ruta.name, 
                    "orden": orden, 
                    "pagina_pdf": pagina.number + 1, 
                    "pagina_impresa": pagina.number + 1 + config.get("desfase_pagina_impresa", 0),
                    **reg}

                # ensure_ascii=False conserva “ ’ – tal cual, en vez de “...
                f.write(json.dumps(registro, ensure_ascii=False) + "\n")
                orden += 1
 
    logger.info("%s: %d bloques en %s. %d páginas excluidas saltadas.", ruta.name, orden, destino, saltadas)


def actualizar_ruta(ruta_actual: Dict[int, str], registro: Dict[str, Any]) -> List[str]:
    if registro["tipo"] == "encabezado":
        nivel = registro["nivel"]
        ruta_actual[nivel] = registro["texto"]

        # Borrar los niveles más profundos que este.
        for n in [n for n in ruta_actual if n > nivel]:
            del ruta_actual[n]

    return [ruta_actual[n] for n in sorted(ruta_actual)]


def normalizar_espacios(texto: str) -> str:
    """
    Quita los caracteres de control y deja un solo espacio donde hay varios.

    La maqueta de GW separa una opción de su coste con "\\x08" y cientos de
    espacios ("- Flails\\x08      +1 point per model"). Los saltos de línea se conservan.
    """
    texto = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", texto)   # caracteres de control, salvo \t y \n
    return re.sub(r"[^\S\n]+", " ", texto).strip()          # varios espacios (también unicode) → uno


def limpiar_texto(texto: str) -> str:
    """
    Deja el texto de un párrafo en líneas lógicas en lugar de líneas de maqueta.

    Los saltos de línea de un párrafo son solo un artefacto del PDF y se
    sustituyen por un espacio, con dos excepciones:

    - Si la línea termina en letra seguida de guion, se une sin espacio y se
      conserva el guion ("sub-" + "phase" da "sub-phase"). En el reglamento los
      guiones de fin de línea son siempre de palabras compuestas.
    - Una línea que solo contiene "•" abre un elemento de lista. Cada elemento
      queda en su propia línea, precedido de "• ".

    Args:
        texto (str): Texto del registro, con las líneas separadas por "\\n".

    Returns:
        str: Texto limpio. Solo contiene "\\n" entre elementos de una lista.
    """
    # La letra delante evita pegar las celdas "-" de una tabla sin detectar.
    texto = re.sub(r"(?<=[A-Za-z])-\n", "-", texto)

    # partes[0] es lo que hay antes de la primera viñeta (casi siempre vacío),
    # y el resto son los elementos de la lista.
    partes = re.split(r"(?m)^•$\n?", texto)

    # split() sin argumentos corta por cualquier espacio o salto de línea y
    # descarta los vacíos, así que une las líneas y quita los espacios sobrantes.
    partes = [" ".join(parte.split()) for parte in partes]

    lineas = [partes[0]] if partes[0] else []
    lineas.extend(f"• {elemento}" for elemento in partes[1:])

    return "\n".join(lineas)
    
 
def extraer_bloques(pagina: pymupdf.Page, layout_config: LayoutConfig, banda_pie: Optional[float] = None) -> Iterator[Dict[str, Any]]:
    """
    Extrae los bloques de texto visibles de una página, con sus líneas y formato.
 
    Descarta las imágenes, el texto oculto bajo la imagen de fondo y las líneas
    que no son horizontales.
 
    Args:
        pagina (pymupdf.Page): Página del PDF de la cual extraer los bloques.
        layout_config (LayoutConfig): Parámetros para detectar negrita y cursiva.
 
    Yields:
        Iterator[Dict[str, Any]]: Bloque con "bbox" y "lineas"; cada línea lleva
            "texto", "tamano", "negrita", "cursiva", "fuente", "bbox" y "celdas".
    """
  
    
    # Estructura de get_text("dict"): bloques -> líneas -> spans 
    # trozos de texto con la misma fuente y tamaño.
    bloques = pagina.get_text("dict")["blocks"]
 
    # Texto oculto. Un PDF se pinta en orden, es decir, lo que va antes en la lista queda
    # debajo. Las etiquetas de los marcadores están escritas antes que la imagen
    # de fondo a página completa, que las tapa. Se busca la posición de esa imagen
    # y se descarta todo lo anterior.
    area_pagina = pagina.rect.width * pagina.rect.height
    fondo = -1  # -1: página sin imagen de fondo, no se descarta nada.
    for i, bloque in enumerate(bloques):
        x0, y0, x1, y1 = bloque["bbox"]
        # type == 1 es imagen. El 90 % del área distingue el fondo de una ilustración.
        if bloque["type"] == 1 and (x1 - x0) * (y1 - y0) > 0.9 * area_pagina:
            fondo = i
 
    for i, bloque in enumerate(bloques):
        if i < fondo: continue
 
        if bloque["type"] == 0:  # Texto
            lineas = []
 
            for linea in bloque.get("lines", []):
                # dir es la dirección de escritura. El valor (1, 0) es horizontal. 
                # Se descarta el texto girado que hace referencia a los
                # rótulos verticales de las tablas.
                if abs(linea["dir"][0] - 1) > 0.01: continue

                # Pie de página: copyright y número de página.
                if banda_pie is not None and linea["bbox"][1] >= banda_pie: continue

                for s in linea["spans"]:
                    s["text"] = RELLENO.sub(" | ", s["text"]).replace("\t", " ")
                    s["text"] = PUNTOS.sub(" – ", s["text"])
 
                # El formato de la línea lo decide su span mayor, buscado solo
                # entre los que tienen texto.
                spans_con_texto = [s for s in linea["spans"] if s["text"].strip()]
                if not spans_con_texto: continue
 
                mayor = max(spans_con_texto, key=lambda s: s["size"])
                lineas.append({
                    # El texto se une con TODOS los spans, en los títulos en
                    # versalitas los espacios son spans propios y, si se filtran,
                    # sale "MODELPROFILES".
                    "texto": normalizar_espacios("".join(s["text"] for s in linea["spans"])),  # todos, con espacios

                    # Redondeo a 0,5 pt para que 17,3 y 17,5 sean el mismo tamaño.
                    "tamano": round(mayor["size"] * 2) / 2,
                    "negrita": es_negrita(mayor, layout_config),
                    "cursiva": es_cursiva(mayor, layout_config),
                    "fuente": mayor["font"],
                    "bbox": linea["bbox"],
                    # Solo se usan si la línea acaba dentro de una tabla.
                    "celdas": partir_en_celdas(linea),
                })
            
            # Bloque sin líneas válidas, por ejemplo, solo texto girado.
            if not lineas: continue
 
            yield {
                "bbox": [round(v, 1) for v in bloque["bbox"]],
                "lineas": lineas,
            }
 
 
def clasificar_bloque(bloque: Dict[str, Any], niveles: Dict[float, int]) -> List[Dict[str, Any]]:
    """
    Divide un bloque en registros con un solo papel cada uno.
 
    PyMuPDF agrupa por cercanía visual, así que un bloque puede traer un título,
    su capitular y el párrafo. Devuelve, en orden de lectura: el encabezado (si
    el bloque empieza por uno), las capitulares y el párrafo con el resto.
 
    Args:
        bloque (Dict[str, Any]): Bloque de extraer_bloques, con "bbox" y "lineas".
        niveles (Dict[float, int]): Mapa tamaño en puntos -> nivel de encabezado.
    """
    registros = []
    bbox = bloque["bbox"]
 
    # La capitular, con fuente Cabazon, no es título ni párrafo, es la primera letra
    # del párrafo siguiente. Se aparta para pegarla en su sitio más adelante.
    capitulares = [l for l in bloque["lineas"] if l["fuente"] == "Cabazon"]
    resto = [l for l in bloque["lineas"] if l["fuente"] != "Cabazon"]
 
    # i = cuántas líneas iniciales forman el encabezado. Solo cuentan las del
    # principio y con el mismo nivel. Un título largo ocupa varias líneas del
    # mismo tamaño ("OVERVIEW" / "OF THE GAME").
    i = 0
    nivel = nivel_linea(resto[0], niveles) if resto else None
    if nivel is not None:
        while i < len(resto) and nivel_linea(resto[i], niveles) == nivel:
            i += 1
 
    if i > 0:
        registros.append({
            "tipo": "encabezado",
            "nivel": nivel,            
            "texto": " ".join(re.sub(r"\s*\.{4,}\s*", " – ", l["texto"]) for l in resto[:i]),
            "bbox": bbox,
            "cursiva": all(l["cursiva"] for l in resto),
            "negrita_inicial": resto[0]["negrita"],
        })
 
    for cap in capitulares:
        registros.append({"tipo": "capitular", "nivel": None, "texto": cap["texto"], "bbox": bbox})
 
    # Lo que queda tras el encabezado es el párrafo.
    resto = resto[i:]
    if resto:
        registros.append({
            "tipo": "parrafo",
            "nivel": None,
            "texto": "\n".join(re.sub(r"\bTo(Hit|Wound)\b", r"To \1", l["texto"]) for l in resto),
            "bbox": bbox,
            "cursiva": all(l["cursiva"] for l in resto),
            "negrita_inicial": resto[0]["negrita"],
        })
 
    return registros


def partir_en_celdas(linea: Dict[str, Any], hueco: float = 4.0) -> List[Dict[str, Any]]:
    """
    Parte una línea del PDF en celdas, cortando por los espacios anormalmente anchos.

    En una tabla, dos celdas vecinas pueden llegar como una sola línea
    ("Combat S+1"). Entre ellas el PDF pone un span que solo contiene espacios y
    mide unos 7 pt, cuando un espacio normal mide unos 2 pt.

    Args:
        linea (Dict[str, Any]): Línea tal como la da get_text("dict"), con "spans" y "bbox".
        hueco (float): Anchura en puntos a partir de la cual un span de espacios separa celdas.

    Returns:
        List[Dict[str, Any]]: Celdas con "texto" y "bbox". Una línea normal da una sola celda.
    """
    grupos: List[List[Dict[str, Any]]] = [[]]

    for span in linea["spans"]:
        ancho = span["bbox"][2] - span["bbox"][0]
        if not span["text"].strip() and ancho > hueco:
            grupos.append([])       # Espacio ancho: empieza una celda nueva.
        else:
            grupos[-1].append(span)

    celdas = []
    for grupo in grupos:
        con_texto = [s for s in grupo if s["text"].strip()]
        if not con_texto: continue

        celdas.append({
            "texto": normalizar_espacios("".join(s["text"] for s in grupo)),
            # x del primer y del último span con texto; y de la línea entera.
            "bbox": (con_texto[0]["bbox"][0], linea["bbox"][1], con_texto[-1]["bbox"][2], linea["bbox"][3]),
        })

    return celdas


def agrupar_filas(elementos: List[Dict[str, Any]], tolerancia: float = 2.0) -> List[List[Dict[str, Any]]]:
    """
    Agrupa en filas los elementos (líneas o celdas) que están a la misma altura.

    Se compara la base, bbox[3], y no el borde superior: celdas con distinto
    tamaño de letra comparten la base.

    Args:
        elementos (List[Dict[str, Any]]): Líneas o celdas, con "texto" y "bbox".
        tolerancia (float): Diferencia máxima de base, en puntos, dentro de una fila.

    Returns:
        List[List[Dict[str, Any]]]: Filas de arriba abajo; cada fila, de izquierda a derecha.
    """
    ordenados = sorted(elementos, key=lambda e: (e["bbox"][3], e["bbox"][0]))

    filas: List[List[Dict[str, Any]]] = []
    base_fila = None  # Base de la fila abierta.

    for elemento in ordenados:
        base = elemento["bbox"][3]
        if base_fila is not None and abs(base - base_fila) <= tolerancia:
            filas[-1].append(elemento)
        else:
            filas.append([elemento])
            base_fila = base

    # Dentro de la fila las bases difieren en décimas, así que se reordena por x.
    return [sorted(fila, key=lambda e: e["bbox"][0]) for fila in filas]


def es_tabla(lineas: List[Dict[str, Any]], niveles: Dict[float, int], tolerancia: float = 2.0) -> bool:
    """
    Decide si las líneas de un bloque forman una tabla en lugar de un párrafo.

    Regla: el bloque tiene más de una fila y alguna con 3 celdas o más, o bien
    tiene 3 filas o más con 2 celdas. Las viñetas no cuentan como celda.

    Un bloque con alguna línea de encabezado nunca es tabla: los títulos en
    versalitas llegan partidos en trozos a la misma altura y cumplirían la regla
    ("THE LONELY TOWER – COMMAND & CONTROL –").

    Args:
        lineas (List[Dict[str, Any]]): Líneas del bloque.
        niveles (Dict[float, int]): Mapa tamaño en puntos -> nivel de encabezado.
        tolerancia (float): Diferencia máxima de base dentro de una fila.
    """
    if any(nivel_linea(linea, niveles) is not None for linea in lineas):
        return False

    filas = [[e for e in fila if e["texto"] != "•"] for fila in agrupar_filas(lineas, tolerancia)]

    con_tres_celdas = len(filas) > 1 and any(len(fila) >= 3 for fila in filas)
    tres_filas_de_dos = sum(1 for fila in filas if len(fila) >= 2) >= 3

    return con_tres_celdas or tres_filas_de_dos


def columnas_tabla(celdas: List[Dict[str, Any]], margen: float = 1.0) -> List[List[float]]:
    """
    Tramos [x0, x1] de las columnas de una tabla, de izquierda a derecha.

    Es el mismo método que detectar_columnas: de la celda más estrecha a la más
    ancha, cada una abre columna, amplía la única que toca o, si toca varias (una
    nota que cruza la tabla), se ignora.

    Args:
        celdas (List[Dict[str, Any]]): Todas las celdas de la tabla, con "bbox".
        margen (float): Solape mínimo, en puntos, para considerar que una celda toca una columna.
    """
    columnas: List[List[float]] = []

    for celda in sorted(celdas, key=lambda c: c["bbox"][2] - c["bbox"][0]):
        tramo = (celda["bbox"][0], celda["bbox"][2])
        tocadas = [c for c in columnas if solape(tramo, c) > margen]

        if not tocadas:
            columnas.append(list(tramo))
        elif len(tocadas) == 1:
            tocadas[0][0] = min(tocadas[0][0], tramo[0])
            tocadas[0][1] = max(tocadas[0][1], tramo[1])

    return sorted(columnas)


def alinear_filas(
    filas: List[List[Dict[str, Any]]],
    columnas: List[List[float]],
    margen: float = 1.0,
) -> List[List[str]]:
    """
    Coloca las celdas de cada fila en su columna, dejando vacías las que falten.

    Así la cabecera "R | S | AP | Special Rules", que no tiene rótulo para la
    columna del nombre, sale con una celda vacía delante y casa con los datos.

    Una fila con una sola celda, que no está en la primera columna, es la
    continuación de la celda de encima (texto en dos renglones) y se une a ella.
    En la primera columna no se une, porque ahí una celda sola suele ser un
    subtítulo de la tabla ("Infantry", "Cavalry").

    Args:
        filas (List[List[Dict[str, Any]]]): Filas de agrupar_filas.
        columnas (List[List[float]]): Columnas de columnas_tabla.
        margen (float): Solape mínimo para asignar una celda a una columna.

    Returns:
        List[List[str]]: Filas de textos, sin las celdas vacías del final.
    """
    resultado: List[List[str]] = []

    for fila in filas:
        textos = [""] * len(columnas)

        for celda in fila:
            tramo = (celda["bbox"][0], celda["bbox"][2])
            tocadas = [i for i, c in enumerate(columnas) if solape(tramo, c) > margen]
            # Si cruza varias columnas se queda en la de más a la izquierda.
            destino = tocadas[0] if tocadas else len(textos) - 1
            textos[destino] = f"{textos[destino]} {celda['texto']}".strip()

        rellenas = [i for i, texto in enumerate(textos) if texto]
        anterior = resultado[-1] if resultado else None

        if (len(rellenas) == 1 and rellenas[0] > 0 and anterior is not None
            and len(anterior) > rellenas[0] and anterior[rellenas[0]]):
            anterior[rellenas[0]] += " " + textos[rellenas[0]]   # Continuación de celda.
            continue

        # Las vacías de la derecha no aportan; las de la izquierda alinean la fila.
        while textos and not textos[-1]:
            textos.pop()

        if textos:
            resultado.append(textos)

    return resultado


def registro_tabla(zona: List[float], lineas: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Construye el registro de una tabla a partir de las líneas que caen en su zona.

    El texto lleva una fila por línea y las celdas separadas por " | ", con
    todas las filas alineadas en las mismas columnas.

    Args:
        zona (List[float]): Rectángulo [x0, y0, x1, y1] de la tabla.
        lineas (List[Dict[str, Any]]): Líneas de los bloques de la zona, con "celdas".
    """
    # Las viñetas no son celdas.
    celdas = [celda for linea in lineas for celda in linea["celdas"] if celda["texto"] != "•"]

    filas = alinear_filas(agrupar_filas(celdas), columnas_tabla(celdas))

    texto = "\n".join(" | ".join(fila) for fila in filas)

    return {
        "tipo": "tabla",
        "nivel": None,
        # Mismo arreglo que en los párrafos: el PDF trae "ToHit" sin espacio.
        "texto": re.sub(r"\bTo(Hit|Wound)\b", r"To \1", texto),
        "bbox": [round(v, 1) for v in zona],
        "cursiva": False,
        "negrita_inicial": False,
    }


def detectar_columnas(
    registros: List[Dict[str, Any]],
    ancho_pagina: float,
    umbral_ancho: float = 0.65,
    margen: float = 20.0,
    min_caracteres: int = 80,
) -> List[List[float]]:
    """Tramos [x0, x1] de las columnas de texto de la página, de izquierda a derecha."""
    tramos = {
        (r["bbox"][0], r["bbox"][2])
        for r in registros
        if r["tipo"] == "parrafo"
        and len(r["texto"]) >= min_caracteres
        and (r["bbox"][2] - r["bbox"][0]) / ancho_pagina <= umbral_ancho
    }

    columnas: List[List[float]] = []

    # De estrecho a ancho: los párrafos normales fijan las columnas antes de que
    # llegue un bloque que pisa dos, y así ese bloque no las fusiona.
    for tramo in sorted(tramos, key=lambda t: t[1] - t[0]):
        tocadas = [c for c in columnas if solape(tramo, c) > margen]

        if not tocadas:
            columnas.append(list(tramo))
        elif len(tocadas) == 1:
            tocadas[0][0] = min(tocadas[0][0], tramo[0])
            tocadas[0][1] = max(tocadas[0][1], tramo[1])
        # Si toca dos o más es un bloque puente y se descarta.

    return sorted(columnas)
 
 
def ordenar_registros(
    registros: List[Dict[str, Any]],
    ancho_pagina: float,
    dos_columnas: bool = True,
    umbral_ancho: float = 0.65,
    margen: float = 20.0
) -> List[Dict[str, Any]]:
    """
    Devuelve los registros de una página en orden de lectura.
 
    Los bloques anchos, como los títulos, introducciones a todo el ancho, etc.,
    cortan la página en franjas. Dentro de cada franja se lee la columna izquierda,
    luego de arriba abajo y después la derecha.
 
    Args:
        registros (List[Dict[str, Any]]): Registros de una página, con su "bbox".
        ancho_pagina (float): Ancho de la página en puntos.
        dos_columnas (bool): False si la maqueta es de una sola columna.
        umbral_ancho (float): Fracción del ancho de página a partir de la cual un
            bloque se considera ancho (una columna ocupa alrededor del 40 %).
        margen (float): Distancia mínima para considerar que un bloque toca una columna.
    """
    # Si es una sola columna basta con ordenar de arriba abajo (bbox[1] es y0).
    if not dos_columnas:
        return sorted(registros, key=lambda r: r["bbox"][1])
 
    columnas = detectar_columnas(registros, ancho_pagina, umbral_ancho, margen)

    def es_ancho(registro: Dict[str, Any]) -> bool:
        x0, _, x1, _ = registro["bbox"]

        # Ocupa más del 65 % del ancho de página.
        if (x1 - x0) / ancho_pagina > umbral_ancho:
            return True

        # No supera el umbral, pero pisa dos o más columnas, por ejemplo, un título que cruza la página.
        return sum(1 for c in columnas if solape((x0, x1), c) > margen) >= 2

        
    # Bloques anchos de arriba abajo. Encabezado, capitular y
    # párrafo de un mismo bloque comparten bbox.
    anchos = sorted({tuple(r["bbox"]) for r in registros if es_ancho(r)}, key=lambda b: b[1])
 
    def clave(registro: Dict[str, Any]) -> Tuple[int, int, float, float]:
        # Python compara las tuplas elemento a elemento, 
        # así que ordenar por ella da el orden de lectura.
        bbox = tuple(registro["bbox"])
        x0, y0 = bbox[0], bbox[1]
 
        if bbox in anchos:
            # El bloque ancho número k abre la franja k + 1 y va el primero.
            return (anchos.index(bbox) + 1, 0, 0, y0)
 
        # Un bloque estrecho pertenece a la franja que indica el número de
        # bloques anchos que tiene por encima.
        franja = sum(1 for ancho in anchos if ancho[1] < y0)
        
        if columnas:
            tramo = (bbox[0], bbox[2])
            columna = max(range(len(columnas)), key=lambda i: solape(tramo, columnas[i]))
            if solape(tramo, columnas[columna]) <= 0:
                # No toca ninguna columna y va detrás de las que tiene a su izquierda.
                columna = sum(1 for c in columnas if c[0] <= x0) - 0.5
        else:
            columna = 0 if x0 < ancho_pagina / 2 else 1   # página sin párrafos largos

        return (franja, 1, columna, y0)
 
    # Los registros con el mismo bbox conservan su orden.
    return sorted(registros, key=clave)
 

def main() -> None:
    """Procesa todos los PDF de data/pdf y deja los JSONL en data/bloques."""    
    entrada = ruta_datos("pdf")
    salida = ruta_datos("bloques")
 
    layout_config = LayoutConfig()
 
    for file in sorted(entrada.glob("*.pdf")):
        logger.info(f"Procesando archivo: {file.name}")
        try:
            procesar_pdf(file, salida, layout_config)
        except Exception as e:
            # Un PDF que falla no detiene el resto.
            logger.error(f"Error al procesar el archivo {file.name}: {e}")
 
 
if __name__ == "__main__":
    main()
 