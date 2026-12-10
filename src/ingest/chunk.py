import argparse
import json
import logging
import statistics
from collections import Counter
from dataclasses import dataclass
from os.path import commonprefix
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
 
from tokenizers import Tokenizer
 
from ingest.config import cargar_config, ruta_raiz
from ingest.utils import configurar_logging, id_fragmento
from ingest.corpus import ruta_datos

import re
 
configurar_logging()
logger = logging.getLogger(__name__)

TIPOS_DOCUMENTO = ("reglamento", "libro_ejercito", "faq")

# Inicio de entrada en los FAQ con fragmentacion "entrada": cada pregunta
# o errata va en su propio fragmento. Se comprueba al principio de cada párrafo.
#
# Formatos que se reconocen:
#   - Games Workshop (inglés):   "Q: Can a unit..."
#   - Asmodee (español):         "P. ¿Puede el Fuego..."  o  "P: ..."
# La respuesta ("A:" / "R.") NO abre entrada: sigue en el mismo fragmento
# que su pregunta, porque pregunta y respuesta solo tienen sentido juntas.
INICIO_PREGUNTA = re.compile(r"(?:Q:|P[.:])\s")

# Inicio de una errata o corrección del FAQ.
#   1.ª alternativa, GW: "*Nombre de la regla*: Change/Add/Delete... ".
#      Hasta 90 caracteres sin ":" ni salto de línea antes del verbo, para no
#      confundirla con una frase normal que tenga dos puntos.
#   2.ª alternativa, Asmodee: "• Página 16, Fuego: ...". Admite viñeta y
#      espacios delante, porque la extracción del PDF a veces los conserva.
INICIO_CORRECCION = re.compile(
    r"\*?[^:\n]{1,90}\*?:\s*(Change|Add|Delete|Replace|Remove|Insert|Reduce|Increase|Under)\b"
    r"|[•\s]*Página\s+\d+"
)

 
@dataclass(frozen=True)
class ChunkConfig:
    objetivo_min: int = 400
    maximo: int = 600
    solape: int = 70
    minimo_suelto: int = 100
    tipos_fuera: tuple = ("cita", "capitular")
    modelo_tokens: str = "BAAI/bge-m3"
    nivel_corte: int = 2

def es_inicio_entrada(reg: Dict[str, Any]) -> bool:
    """True si el registro abre una pregunta o una corrección del FAQ."""
    if reg["tipo"] == "parrafo":
        return bool(INICIO_PREGUNTA.match(reg["texto"]) or INICIO_CORRECCION.match(reg["texto"]))
    if reg["tipo"] == "tabla":   # extract a veces mete la corrección en la tabla
        return any(INICIO_CORRECCION.match(l) for l in reg["texto"].split("\n")[:2])
    return False


def agrupar_entradas(registros, config, secciones_fuera: Sequence[str] = ()):
    """
    Agrupa los registros de un FAQ en entradas: una por pregunta o corrección.

    Por qué: en un FAQ, cada pregunta trata un tema distinto. Si se agrupan por
    sección, como en agrupar_bloques, un fragmento mezcla ocho o diez preguntas, 
    y su vector es un promedio que no se parece a ninguna, así que la búsqueda 
    prefiere el reglamento aunque la respuesta oficial esté en el FAQ. 
    Con una entrada por fragmento, cada vector representa una sola duda.

    Cómo: un encabezado o un inicio de entrada cierra la entrada en curso; 
    el resto, es decir, respuesta, notas, viñetas, tablas) se añade a ella.
    Los encabezados no se incluyen porque ya van en la ruta. Una entrada de más de
    config.maximo tokens se parte con agrupar_bloques.

    Args:
        registros (List[Dict[str, Any]]): Registros ordenados, con "n_tokens".
        config (ChunkConfig): Configuración de fragmentación.
        secciones_fuera (Sequence[str]): Secciones de primer nivel que se saltan.

    Returns:
        List[List[Dict[str, Any]]]: Grupos de registros, en orden de lectura.
    """
    entradas, actual = [], []
    for reg in registros:
        if reg["tipo"] in config.tipos_fuera:
            continue
        if reg["ruta"] and reg["ruta"][0] in secciones_fuera:
            continue
        if reg["tipo"] == "encabezado" or es_inicio_entrada(reg):
            if actual:
                entradas.append(actual)
            actual = []
        if reg["tipo"] != "encabezado":      # el encabezado ya va en la ruta
            actual.append(reg)
    if actual:
        entradas.append(actual)

    grupos = []
    for entrada in entradas:                 # si la entrada es muy grande, hacemos el troceo normal
        if sum(r["n_tokens"] for r in entrada) > config.maximo:
            grupos.extend(agrupar_bloques(entrada, config))
        else:
            grupos.append(entrada)
    return grupos
 
def leer_bloques(ruta: Path) -> List[Dict[str, Any]]:
    """
    Lee un JSONL de bloques y devuelve sus registros ordenados por "orden".
 
    Args:
        ruta (Path): Fichero data/bloques/<pdf>.jsonl.
 
    Returns:
        List[Dict[str, Any]]: Registros en orden de lectura. Las líneas vacías se ignoran.
    """
    with ruta.open(encoding="utf-8") as f:
        registros = [json.loads(linea) for linea in f if linea.strip()]
 
    return sorted(registros, key=lambda r: r["orden"])
 
 
def contar_tokens(registros: List[Dict[str, Any]], tokenizer: Tokenizer) -> List[Dict[str, Any]]:
    """
    Cuenta los tokens de cada registro y los guarda en el campo n_tokens.
 
    Se cuentan sin tokens especiales: esos los añade el modelo una vez por fragmento.
 
    Args:
        registros (List[Dict[str, Any]]): Registros con "texto". Se modifican.
        tokenizer (Tokenizer): Tokenizador del modelo de embeddings.
 
    Returns:
        List[Dict[str, Any]]: Los mismos registros, con "n_tokens".
    """
    if not registros:
        return registros
 
    codif = tokenizer.encode_batch([r["texto"] for r in registros], add_special_tokens=False)
    for reg, c in zip(registros, codif):
        reg["n_tokens"] = len(c.ids)
 
    return registros

 
def tiene_contenido(grupo: List[Dict[str, Any]]) -> bool:
    """
    Indica si un grupo tiene algo propio que indexar.
 
    Un grupo hecho solo de la cola de solape, o solo de subtítulos, no lo tiene.
 
    Args:
        grupo (List[Dict[str, Any]]): Registros del grupo.
 
    Returns:
        bool: True si hay al menos un párrafo o tabla que no sea solape.
    """
    return any(not r.get("solape") and r["tipo"] != "encabezado" for r in grupo)
 
 
def cerrar(grupos: List[List[Dict[str, Any]]], actual: List[Dict[str, Any]], nuevos: int) -> None:
    """
    Añade el grupo en curso a la lista de grupos si tiene contenido nuevo.
 
    Un grupo que solo contiene la cola de solape del anterior, o solo
    subtítulos, no se emite: sería un fragmento repetido o vacío. Los
    subtítulos que queden al final (una subsección sin texto) se quitan.
 
    Args:
        grupos (List[List[Dict[str, Any]]]): Grupos ya cerrados. Se modifica.
        actual (List[Dict[str, Any]]): Registros del grupo en curso. No se modifica.
        nuevos (int): Registros añadidos desde el último cierre, sin contar la cola.
    """
    if not (actual and nuevos > 0 and tiene_contenido(actual)):
        return
 
    fin = len(actual)
    while actual[fin - 1]["tipo"] == "encabezado":
        fin -= 1
    grupos.append(actual[:fin])
 
 
def cola_solape(grupo: List[Dict[str, Any]], objetivo: int) -> List[Dict[str, Any]]:
    """ 
    Se recorre el grupo desde el final y se toman registros enteros. Si el
    último pasa de dos veces el objetivo, no se repite, el solape sería
    demasiado grande, y se devuelve una lista vacía.
 
    Args:
        grupo (List[Dict[str, Any]]): Registros del grupo que se acaba de cerrar.
        objetivo (int): Tokens de solape buscados (ChunkConfig.solape).
 
    Returns:
        List[Dict[str, Any]]: Copias de los registros de la cola, en su orden
        original y marcadas con "solape": True. Vacía si no hay solape posible.
    """
    cola = []
    total = 0
    for reg in reversed(grupo):
        if reg["tipo"] == "tabla":
            break
        if total + reg["n_tokens"] > 2 * objetivo:
            break
        cola.append({**reg, "solape": True})
        total += reg["n_tokens"]
        if total >= objetivo:
            break
 
    cola.reverse()
    return cola
 
 
def nivel_corte(reg: Dict[str, Any], config: ChunkConfig, secciones_por_regla: Sequence[str]) -> int:
    """
    Nivel de corte que corresponde a un registro.

    Por qué: en una sección que es una lista de reglas cortas (Universal Special
    Rules: 76 reglas, ~110 tokens de mediana), agrupar por tamaño junta cuatro o
    cinco reglas en un fragmento y, si se parte a mitad de una, el trozo pierde el
    nombre. Una pregunta que cita la regla por su nombre ya no la encuentra.
    En esas secciones se corta un nivel más abajo: un fragmento por regla.

    Args:
        reg (Dict[str, Any]): Registro con "ruta".
        config (ChunkConfig): Configuración de fragmentación.
        secciones_por_regla (Sequence[str]): Secciones del nivel config.nivel_corte
            que se cortan por regla (documentos.yaml).

    Returns:
        int: config.nivel_corte, o uno más si el registro está en una de esas secciones.
    """
    ruta = reg["ruta"]
    n = config.nivel_corte
    if len(ruta) >= n and ruta[n - 1] in secciones_por_regla:
        return n + 1
    return n


def agrupar_bloques(registros: List[Dict[str, Any]], config: ChunkConfig, secciones_fuera = list(),
                    secciones_por_regla: Sequence[str] = ()) -> List[List[Dict[str, Any]]]:
    """
    Agrupa los registros en grupos de como mucho 'config.maximo' tokens.
 
    Reglas:
    - Los tipos de config.tipos_fuera (citas, capitulares) se saltan.
    - Un encabezado de nivel <= config.nivel_corte, o un cambio de sección a
      ese nivel, cierra el grupo en curso sin solape. En las secciones de
      secciones_por_regla el nivel de corte es uno más (ver nivel_corte). Ese encabezado no entra
      en ningún grupo y los de nivel más profundo entran como una línea más.
    - Una tabla que cabe en el grupo entra como un párrafo más, de esta forma una regla
      y su tabla de perfil van juntas.
    - Solo una tabla de más de config.maximo tokens forma un grupo propio.
    - Cuando el siguiente registro haría pasar del máximo, se cierra el grupo
      y el siguiente empieza con la cola de solape. Si la cola más el registro
      no caben, se empieza sin cola.
    - Un subtítulo nunca queda al final de un grupo, se pasa al siguiente.
 
    Args:
        registros (List[Dict[str, Any]]): Registros ordenados por "orden", con "n_tokens".
        config (ChunkConfig): Configuración de fragmentación.
        secciones_fuera (Sequence[str]): Secciones de primer nivel que se saltan.
        secciones_por_regla (Sequence[str]): Secciones que se cortan por regla.
 
    Returns:
        List[List[Dict[str, Any]]]: Grupos de registros, en orden de lectura.
    """
    grupos: List[List[Dict[str, Any]]] = []
    actual: List[Dict[str, Any]] = []
    total = 0
    nuevos = 0
    seccion_actual: Optional[List[str]] = None
 
    for reg in registros:
        if reg["tipo"] in config.tipos_fuera:
            continue

        if reg["ruta"] and reg["ruta"][0] in secciones_fuera:
            continue
 
        n = reg["n_tokens"]
 
        # Cambio de sección al nivel de corte: cierra sin solape.
        nivel = nivel_corte(reg, config, secciones_por_regla)
        seccion = reg["ruta"][:nivel]
        corta = reg["tipo"] == "encabezado" and reg["nivel"] <= nivel
        if corta or seccion != seccion_actual:
            cerrar(grupos, actual, nuevos)
            actual, total, nuevos = [], 0, 0
            seccion_actual = seccion
            if corta:
                continue
 
        # Tabla demasiado grande: grupo propio.
        if reg["tipo"] == "tabla" and n > config.maximo:
            cerrar(grupos, actual, nuevos)
            grupos.append([reg])
            actual, total, nuevos = [], 0, 0
            continue
 
        # No cabe: cierra y empieza otro con la cola de solape.
        if total + n > config.maximo:
            if nuevos > 0:
                # Un subtítulo al final pasa al grupo siguiente.
                pendiente = []
                if actual[-1]["tipo"] == "encabezado" and not actual[-1].get("solape"):
                    pendiente = [actual.pop()]
                    nuevos -= 1
                cerrar(grupos, actual, nuevos)
                actual = cola_solape(actual, config.solape)
                total = sum(r["n_tokens"] for r in actual)
                nuevos = 0
                if pendiente and total + pendiente[0]["n_tokens"] + n > config.maximo:
                    actual, total = [], 0
                actual += pendiente
                total += sum(r["n_tokens"] for r in pendiente)
                nuevos += len(pendiente)
            if total + n > config.maximo:
                # Ni con la cola cabe: se empieza sin solape (conservando el subtítulo si lo hay).
                actual = [r for r in actual if not r.get("solape")]
                total = sum(r["n_tokens"] for r in actual)
 
        if n > config.maximo:
            logger.warning("Registro de %d tokens en orden %s: supera el máximo",
                           n, reg.get("orden"))
 
        actual.append(reg)
        total += n
        nuevos += 1
 
    cerrar(grupos, actual, nuevos)
    return grupos

 
def construir_fragmento(grupo: List[Dict[str, Any]], metadata: Dict[str, Any],
                        tokenizer: Tokenizer) -> Dict[str, Any]:
    """
    Convierte un grupo de registros en el fragmento que se indexará.
 
    La sección es el prefijo común de las rutas del grupo. Un fragmento de una
    sola regla conserva su ruta completa y uno que abarca varias subsecciones
    se queda en la sección que las contiene. En ese caso, texto_embed lleva
    además una línea con los nombres de esas subsecciones: si el grupo empieza
    a mitad de una regla, su nombre no está en el texto y sin esa línea el
    vector no lo recoge.
 
    Args:
        grupo (List[Dict[str, Any]]): Registros del grupo (salida de agrupar_bloques).
        metadata (Dict[str, Any]): Configuración del PDF; debe tener "version".
        tokenizer (Tokenizer): Tokenizador con el que se cuenta "n_tokens".
 
    Returns:
        Dict[str, Any]: Fragmento con texto, texto_embed, metadatos e id.
    """
    seccion = list(commonprefix([r["ruta"] for r in grupo]))
    seccion_txt = " > ".join(seccion)
    
    texto = "\n\n".join(r["texto"] for r in grupo)
    # El guion blando (\xad) marca un corte de palabra al final de línea: se quita y se une.
    texto = re.sub(r"\xad\s*", "", texto)

    subsecciones = list(dict.fromkeys(r["ruta"][len(seccion)] for r in grupo
                                      if len(r["ruta"]) > len(seccion)))
    cabecera = "\n".join(c for c in (seccion_txt, "; ".join(subsecciones)) if c)
    texto_embed = f"{cabecera}\n\n{texto}" if cabecera else texto
    n_tokens = len(tokenizer.encode(texto_embed, add_special_tokens=False).ids)
 
    solo_tabla = len(grupo) == 1 and grupo[0]["tipo"] == "tabla"
 
    fragmento = {
        "documento": grupo[0]["pdf"],
        "version": metadata["version"],
        "texto": texto,
        "tipo": "tabla" if solo_tabla else "texto",
        "tiene_tabla": any(r["tipo"] == "tabla" for r in grupo),
        "seccion": seccion,
        "seccion_txt": seccion_txt,
        "pagina_inicio": min(r["pagina_impresa"] for r in grupo),
        "pagina_fin": max(r["pagina_impresa"] for r in grupo),
        "pagina_pdf_inicio": min(r["pagina_pdf"] for r in grupo),
        "orden_inicio": min(r["orden"] for r in grupo),
        "orden_fin": max(r["orden"] for r in grupo),
        "texto_embed": texto_embed,
        "n_tokens": n_tokens,
        "n_tokens_solape": sum(r["n_tokens"] for r in grupo if r.get("solape")),
        "tipo_documento": metadata["tipo_documento"],
    }
    fragmento["id"] = id_fragmento(fragmento)
 
    return fragmento
 
 
def escribir_fragmentos(fragmentos: List[Dict[str, Any]], destino: Path) -> None:
    """
    Escribe los fragmentos en un JSONL, uno por línea.
 
    Args:
        fragmentos (List[Dict[str, Any]]): Fragmentos de un documento.
        destino (Path): Fichero data/fragmentos/<pdf>.jsonl. Se sobrescribe.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as f:
        for frag in fragmentos:
            # ensure_ascii=False conserva “ ’ – tal cual.
            f.write(json.dumps(frag, ensure_ascii=False) + "\n")
 
 
def resumir(fragmentos: List[Dict[str, Any]], config: ChunkConfig) -> Dict[str, Any]:
    """
    Calcula las estadísticas de un conjunto de fragmentos para el log.
 
    Args:
        fragmentos (List[Dict[str, Any]]): Fragmentos de un documento.
        config (ChunkConfig): Para el umbral de fragmento corto.
 
    Returns:
        Dict[str, Any]: Recuento por tipo, distribución de tokens de los de texto,
        cuántos son cortos, cuántos llevan tabla e ids repetidos.
    """
    tokens = sorted(f["n_tokens"] for f in fragmentos if f["tipo"] == "texto")
    ids = [f["id"] for f in fragmentos]
    resumen: Dict[str, Any] = {
        "fragmentos": len(fragmentos),
        "por_tipo": dict(Counter(f["tipo"] for f in fragmentos)),
        "con_tabla": sum(f["tiene_tabla"] for f in fragmentos),
        "sin_seccion": sum(not f["seccion"] for f in fragmentos),
        "ids_repetidos": len(ids) - len(set(ids)),
    }
    if tokens:
        resumen.update({
            "min": tokens[0],
            "mediana": statistics.median(tokens),
            "p95": tokens[int(len(tokens) * 0.95)] if len(tokens) > 1 else tokens[0],
            "max": tokens[-1],
            f"menos_de_{config.minimo_suelto}": sum(t < config.minimo_suelto for t in tokens),
        })
    return resumen
 
# Según el tipo de fragmentación que hayamos configurado en documentos.yaml,
# se llamara a un modo de fragmentación u otro. Para FAQ será agrupar_entradas,
# mientras que para para reglamentos y libros de ejército será agrupar_bloque
TIPO_FRAGMENTACION = {"secciones": agrupar_bloques, "entrada": agrupar_entradas}

def procesar_archivo(ruta: Path, destino_dir: Path, config: ChunkConfig,
                     tokenizer: Tokenizer) -> Optional[Dict[str, Any]]:
    """
    Fragmenta un fichero de bloques y escribe su JSONL de fragmentos.
 
    Args:
        ruta (Path): Fichero data/bloques/<pdf>.jsonl.
        destino_dir (Path): Carpeta data/fragmentos.
        config (ChunkConfig): Configuración de fragmentación.
        tokenizer (Tokenizer): Tokenizador del modelo de embeddings.
 
    Returns:
        Optional[Dict[str, Any]]: Resumen del fichero, o None si se ha saltado.
    """
    metadata = cargar_config(ruta)
    if "version" not in metadata:
        logger.error("%s: falta 'version' en su yaml de config/corpus/<corpus>/ingest; se salta", ruta.stem)
        return None

    # si se te no existe la clave "tipo_documento" o no está definida en el yaml, 
    # el PDF no se fragmenta y se veen el log, 
    # en vez de salir null y romper el filtro.
    tipo = metadata.get("tipo_documento")
    if tipo not in TIPOS_DOCUMENTO:
        logger.error("%s: tipo_documento '%s' no válido (opciones: %s); se salta",
                    ruta.stem, tipo, ", ".join(TIPOS_DOCUMENTO))
        return None
 
    registros = contar_tokens(leer_bloques(ruta), tokenizer)
    if not registros:
        logger.warning("%s: sin bloques; se salta", ruta.stem)
        return None
 
    #grupos = agrupar_bloques(registros, config, metadata.get("secciones_fuera", []))

    modo = metadata.get("fragmentacion", "secciones")
    if modo not in TIPO_FRAGMENTACION:
        raise ValueError(f"{ruta.stem}: fragmentacion '{modo}' no válida, usa {list(TIPO_FRAGMENTACION)}")
    secciones_fuera = metadata.get("secciones_fuera", [])
    if modo == "secciones":
        grupos = agrupar_bloques(registros, config, secciones_fuera,
                                 metadata.get("secciones_por_regla", []))
    else:
        grupos = TIPO_FRAGMENTACION[modo](registros, config, secciones_fuera)

    fragmentos = [construir_fragmento(g, metadata, tokenizer) for g in grupos]
    escribir_fragmentos(fragmentos, destino_dir / f"{ruta.stem}.jsonl")
 
    resumen = resumir(fragmentos, config)
    if resumen["ids_repetidos"]:
        logger.error("%s: %d ids repetidos", ruta.stem, resumen["ids_repetidos"])
    logger.info("%s: %s", ruta.stem, resumen)
    return resumen
 
 
def main() -> None:
    """Fragmenta todos los ficheros de data/bloques, o solo el indicado con --pdf."""
    parser = argparse.ArgumentParser(description="Fragmenta los bloques extraídos (T7, paso 2).")
    parser.add_argument("--pdf", help="Nombre del PDF sin extensión; por defecto, todos.")
    args = parser.parse_args()
 
    origen = ruta_datos("bloques")
    destino = ruta_datos("fragmentos")
    config = ChunkConfig()
 
    rutas = sorted(origen.glob("*.jsonl"))
    if args.pdf:
        rutas = [r for r in rutas if r.stem == args.pdf]
    if not rutas:
        logger.error("No hay ficheros que procesar en %s", origen)
        return
 
    tokenizer = Tokenizer.from_pretrained(config.modelo_tokens)
 
    procesados = 0
    for ruta in rutas:
        if procesar_archivo(ruta, destino, config, tokenizer) is not None:
            procesados += 1
 
    logger.info("Fragmentados %d de %d ficheros en %s", procesados, len(rutas), destino)
 
 
if __name__ == "__main__":
    main()
 