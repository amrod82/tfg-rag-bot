import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Set, Tuple
from ingest.config import ruta_raiz, ruta_config, cargar_documento
from ingest.resumen import escribir_resumen, escribir_resumen_general

import pymupdf
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

@dataclass
class LayoutConfig:
    zona_margen: float = 0.12
    repeticion_min: float = 0.3
    paginas_muestra: int = 15
    forzar: bool = False
    volcar_imagenes: bool = False
    negrita_flag: int = 1 << 4
    cursiva_flag: int = 1 << 1


def normalizar(texto: str) -> str:
    """Sustituye números por '#' para agrupar cabeceras numéricas dinámicas."""
    return re.sub(r"\d+", "#", texto.strip().lower())


def es_negrita(span: Dict[str, Any], config: LayoutConfig) -> bool:
    return bool(span["flags"] & config.negrita_flag) or "bold" in span["font"].lower()


def es_cursiva(span: Dict[str, Any], config: LayoutConfig) -> bool:
    return bool(span["flags"] & config.cursiva_flag) or "italic" in span["font"].lower()


def _niveles_encabezado(titulos: Counter, paginas: Dict, cuerpo: float) -> List[float]:
    """Tamaños mayores que el cuerpo (con margen) y con presencia mínima, de mayor a menor."""
    tamanos = {t for (t, negrita), n in titulos.items()
               if negrita and t > cuerpo + 0.4 and n >= 5}
    return sorted(tamanos, reverse=True)[:4]


def _es_dos_columnas(bloques_x0: List[Tuple[float, float]]) -> bool:
    """Dos columnas si los bloques estrechos se reparten a ambos lados de la página."""
    estrechos = [x0 for x0, ancho in bloques_x0 if ancho < 0.55]
    izq = sum(1 for x0 in estrechos if x0 < 0.45)
    der = len(estrechos) - izq
    total = len(bloques_x0) or 1
    return izq > 0.2 * total and der > 0.2 * total
 
 
def _desfase_pagina(numeros_pie: Dict[int, int]) -> int:
    """Diferencia más frecuente entre la página impresa y la del PDF."""
    if not numeros_pie:
        return 0
    return Counter(impresa - pdf for pdf, impresa in numeros_pie.items()).most_common(1)[0][0]


def extraer_lineas(pagina: pymupdf.Page) -> Iterator[Dict[str, Any]]:
    """Generador tipado para la extracción de líneas con su metadata (bbox, spans)."""
    datos = pagina.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
    for bloque in datos.get("blocks", []):
        if bloque.get("type") != 0:  # Omitir imágenes puras en esta pasada
            continue
        for linea in bloque.get("lines", []):
            spans = [s for s in linea.get("spans", []) if s.get("text", "").strip()]
            if spans:
                yield {
                    "texto": "".join(s["text"] for s in spans).strip(),
                    "bbox": linea["bbox"],
                    "bloque_bbox": bloque["bbox"],
                    "spans": spans,
                }


def _rango_paginas(toc: List[list], n_paginas: int, meta: Dict[str, Any]) -> Tuple[int, int]:
    if "paginas" in meta:
        return tuple(meta["paginas"])
    if "desde_marcador" in meta:
        buscado = meta["desde_marcador"].strip().lower()
        inicio = next((p for _, t, p in toc if t.strip().lower() == buscado), None)
        if inicio is None:
            raise ValueError(f"marcador no encontrado: {meta['desde_marcador']}")
        return inicio, n_paginas
    return 1, n_paginas


def analizar_documento(doc: pymupdf.Document, config: LayoutConfig, inicio: int, fin: int) -> Dict[str, Any]:
    """Analiza métricas de fuentes y disposición espacial para perfilar la maqueta."""
    caracteres: Counter = Counter()
    fuentes: Counter = Counter()
    ejemplos: Dict[Tuple[float, bool], List[str]] = defaultdict(list)
    arriba: Dict[str, Set[int]] = defaultdict(set)
    abajo: Dict[str, Set[int]] = defaultdict(set)
    pos_arriba: Dict[str, List[float]] = defaultdict(list)
    pos_abajo: Dict[str, List[float]] = defaultdict(list)
    numeros_pie: Dict[int, int] = {}
    bloques_x0: List[Tuple[float, float]] = []
    paginas_sin_texto: List[int] = []
    titulos: Counter = Counter()
    paginas_titulo: Dict[Tuple[float, bool], Set[int]] = defaultdict(set)

    for pagina in doc.pages(inicio -1, fin):
        alto, ancho = pagina.rect.height, pagina.rect.width
        hay_texto = False
        vistos: Set[Tuple[float, ...]] = set()
        
        for ln in extraer_lineas(pagina):
            hay_texto = True
            for s in ln["spans"]:
                clave = (round(s["size"] * 2) / 2, es_negrita(s, config))
                texto_limpio = s["text"].strip()
                caracteres[clave] += len(texto_limpio)
                fuentes[(s["font"], round(s["size"], 1))] += len(texto_limpio)
                
                if len(ejemplos[clave]) < 6 and ln["texto"] not in ejemplos[clave]:
                    ejemplos[clave].append(ln["texto"][:70])

            if len(ln["texto"]) >= 3:
                mayor = max(ln["spans"], key=lambda s: s["size"])
                clave_ln = (round(mayor["size"] * 2) / 2, es_negrita(mayor, config))
                titulos[clave_ln] += len(ln["texto"])
                paginas_titulo[clave_ln].add(pagina.number)
            
            x0, y0, _, y1 = ln["bbox"]
            norm = normalizar(ln["texto"])
            
            if y1 <= alto * config.zona_margen:
                arriba[norm].add(pagina.number)
                pos_arriba[norm].append(y1)
            elif y0 >= alto * (1 - config.zona_margen):
                abajo[norm].add(pagina.number)
                pos_abajo[norm].append(y0)
                if re.fullmatch(r"\d{1,3}", ln["texto"]):
                    numeros_pie[pagina.number + 1] = int(ln["texto"])
            
            bb = tuple(round(v) for v in ln["bloque_bbox"])
            if bb not in vistos:
                vistos.add(bb)
                bloques_x0.append((ln["bloque_bbox"][0] / ancho, (ln["bloque_bbox"][2] - ln["bloque_bbox"][0]) / ancho))
                
        if not hay_texto:
            paginas_sin_texto.append(pagina.number + 1)

    n_paginas = fin - inicio + 1
    repetidas_arriba = {t: len(p) for t, p in arriba.items() if len(p) >= max(2, n_paginas * config.repeticion_min)}
    repetidas_abajo = {t: len(p) for t, p in abajo.items() if len(p) >= max(2, n_paginas * config.repeticion_min)}
    
    banda_cabecera = max((max(pos_arriba[t]) for t in repetidas_arriba), default=None)
    banda_pie = min((min(pos_abajo[t]) for t in repetidas_abajo), default=None)

    return {
        "caracteres": caracteres,
        "fuentes": fuentes,
        "ejemplos": ejemplos,
        "repetidas_arriba": repetidas_arriba,
        "repetidas_abajo": repetidas_abajo,
        "banda_cabecera": banda_cabecera,
        "banda_pie": banda_pie,
        "numeros_pie": numeros_pie,
        "bloques_x0": bloques_x0,
        "paginas_sin_texto": paginas_sin_texto,
        "titulos": titulos,
        "paginas_titulo": {k: sorted(v) for k, v in paginas_titulo.items()},
    }


def generar_perfil(config_datos: Dict[str, Any]) -> str:
    """Crea una huella determinista para agrupar documentos con misma estructura."""
    clave = [
        config_datos.get("fuente_cuerpo"),
        config_datos.get("cuerpo_pt"),
        sorted(config_datos.get("encabezados_pt", {}).values()),
        config_datos.get("dos_columnas")
    ]
    return hashlib.sha1(json.dumps(clave).encode()).hexdigest()[:6]


def calcular_config(doc: pymupdf.Document, analisis: Dict[str, Any]) -> Dict[str, Any]:
    """Traduce el análisis del documento a los valores que leerá el extractor."""
    caracteres: Counter = analisis["caracteres"]
    if not caracteres:
        raise ValueError("el documento no tiene texto extraíble")
 
    cuerpo = max(caracteres, key=caracteres.get)[0]
    niveles = _niveles_encabezado(analisis["titulos"], analisis["paginas_titulo"], cuerpo)
    banda_cabecera = analisis["banda_cabecera"]
    banda_pie = analisis["banda_pie"]
 
    config_datos: Dict[str, Any] = {
        "cuerpo_pt": cuerpo,
        "fuente_cuerpo": analisis["fuentes"].most_common(1)[0][0][0],
        "encabezados_pt": {nivel: tam for nivel, tam in enumerate(niveles, start=1)},
        "banda_cabecera_pt": round(banda_cabecera + 2) if banda_cabecera is not None else None,
        "banda_pie_pt": round(banda_pie - 2) if banda_pie is not None else None,
        "alto_pagina_pt": round(doc[0].rect.height),
        "ancho_pagina_pt": round(doc[0].rect.width),
        "dos_columnas": _es_dos_columnas(analisis["bloques_x0"]),
        "usar_marcadores": bool(doc.get_toc()),
        "desfase_pagina_impresa": _desfase_pagina(analisis["numeros_pie"]),
        "paginas_sin_texto": analisis["paginas_sin_texto"],
    }
    config_datos["perfil"] = generar_perfil(config_datos)
    logger.info(
        "Config: cuerpo %s pt, encabezados %s, dos columnas %s, perfil %s",
        cuerpo, niveles, config_datos["dos_columnas"], config_datos["perfil"],
    )
    return config_datos


def calcular_sha256(ruta: Path) -> str:
    """Huella del PDF, leída por bloques de 1 MiB para no cargarlo entero en memoria."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()
 
 
def escribir_yaml(ruta: Path, datos: Dict[str, Any], destino: Path) -> None:
    """Guarda la configuración de un PDF con su huella, para no regenerarla si no cambia."""
    cabecera = (
        f"# Generado por explore.py el {datetime.now():%d/%m/%Y %H:%M} a partir de {ruta.name}.\n"
        f"# No lo edites: las correcciones van en {destino.stem}.override.yaml\n"
    )
    contenido = {"pdf": ruta.name, "sha256": calcular_sha256(ruta), **datos}
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        cabecera + yaml.safe_dump(contenido, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    logger.info("Configuración guardada en %s", destino)


def procesar_pdf(ruta: Path, directorio_salida: Path, layout_config: LayoutConfig) -> Dict[str, Any]:
    """Flujo principal por documento con trazas integradas."""
    logger.info(f"Analizando documento: {ruta.name}")

    meta = cargar_documento(ruta)
    destino_yaml = ruta_config(ruta)
    if destino_yaml.exists() and not layout_config.forzar:
        previo = yaml.safe_load(destino_yaml.read_text(encoding="utf-8")) or {}
        if previo.get("sha256") == calcular_sha256(ruta) and previo.get("meta", {}) == meta:
            logger.info(f"Configuración previa válida en {destino_yaml}, omitiendo análisis.")
            inicio, fin = previo.get("paginas_incluidas", [1, None])
            paginas = fin - inicio + 1 if fin else "–"
            return {"estado": "omitido", "paginas": paginas, **previo}

    try:
        with pymupdf.open(ruta) as doc:
            toc = doc.get_toc()  
            n_paginas = len(doc)

            inicio, fin = _rango_paginas(toc, n_paginas, meta)

            analisis = analizar_documento(doc, layout_config, inicio, fin)
            
            config_datos = calcular_config(doc, analisis)
            config_datos["meta"] = meta
            config_datos["paginas_incluidas"] = [inicio, fin]
            if "desfase_pagina_impresa" in meta:
                config_datos["desfase_pagina_impresa"] = meta["desfase_pagina_impresa"]
                
            escribir_resumen(ruta, toc, n_paginas, analisis, config_datos, directorio_salida, layout_config.repeticion_min)
        escribir_yaml(ruta, config_datos, destino_yaml)

        logger.info(f"Éxito: {ruta.name} procesado correctamente ({fin - inicio + 1} páginas).")
        return {"pdf": ruta.name, "estado": "generado", "paginas": fin - inicio + 1, **config_datos}    
    except Exception as e:
        logger.error(f"Error procesando {ruta.name}: {str(e)}", exc_info=True)
        return {"pdf": ruta.name, "estado": f"error: {str(e)}"}


def main() -> None:
    entrada = ruta_raiz() / "data/pdf"
    salida = ruta_raiz() / "data/exploracion"
    
    if not entrada.exists():
        logger.error(f"El directorio de entrada no existe: {entrada}")
        return

    pdfs = [entrada] if entrada.is_file() else sorted(entrada.rglob("*.pdf"), key=str)
    if not pdfs:
        logger.warning(f"No se encontraron PDFs en {entrada}")
        return
        
    layout_config = LayoutConfig()
    resultados = [procesar_pdf(ruta, salida, layout_config) for ruta in pdfs]
    escribir_resumen_general(resultados, salida)


if __name__ == "__main__":
    main()