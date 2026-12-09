"""
Ingesta completa de los PDF de data/pdf: explora, extrae, verifica y fragmenta.

Uso: tow-ingest [--pdf NOMBRE] [--desde PASO] [--forzar] [--sin-verificar]
Termina con código 1 si algún PDF falla en algún paso.
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from tokenizers import Tokenizer

from ingest import chunk, explore, extract, verify
from ingest.config import LayoutConfig, ruta_raiz
from ingest.resumen import escribir_resumen_general
from ingest.utils import configurar_logging
from ingest.corpus import ruta_datos

configurar_logging()
logger = logging.getLogger(__name__)

PASOS = ["explore", "extract", "verify", "chunk"]


def rutas_datos() -> Dict[str, Path]:
    datos = ruta_raiz() / "data"
    return {n: ruta_datos(n) for n in ("pdf", "exploracion", "bloques", "verificacion", "fragmentos")}


def listar_pdfs(entrada: Path, nombre: Optional[str] = None) -> List[Path]:
    """PDF de la carpeta de entrada (sin subcarpetas), o solo el indicado."""
    pdfs = sorted(entrada.glob("*.pdf"))
    if nombre:
        pdfs = [p for p in pdfs if p.stem == nombre]
    return pdfs


def paso_explore(pdfs, rutas, layout, fallos, informe) -> List[Path]:
    resultados = [explore.procesar_pdf(p, rutas["exploracion"], layout) for p in pdfs]
    escribir_resumen_general(resultados, rutas["exploracion"])
    ok = []
    for pdf, r in zip(pdfs, resultados):
        if str(r.get("estado", "")).startswith("error"):
            fallos[pdf.name] = f"explore: {r['estado']}"
        else:
            ok.append(pdf)
    return ok


def paso_extract(pdfs, rutas, layout, fallos, informe) -> List[Path]:
    ok = []
    for pdf in pdfs:
        try:
            extract.procesar_pdf(pdf, rutas["bloques"], layout)
            ok.append(pdf)
        except Exception as e:
            logger.exception("extract falló en %s", pdf.name)
            fallos[pdf.name] = f"extract: {e}"
    return ok


def paso_verify(pdfs, rutas, layout, fallos, informe) -> List[Path]:
    ok, resultados = [], []
    for pdf in pdfs:
        try:
            r = verify.verificar_pdf(pdf, rutas["bloques"] / f"{pdf.stem}.jsonl")
        except Exception as e:
            logger.exception("verify falló en %s", pdf.name)
            fallos[pdf.name] = f"verify: {e}"
            continue
        verify.escribir_informe(r, rutas["verificacion"])
        resultados.append(r)
        informe.setdefault(pdf.name, {})["cobertura"] = r["cobertura"]
        ok.append(pdf)
    if resultados:
        verify.escribir_informe_general(resultados, rutas["verificacion"])
    return ok


def paso_chunk(pdfs, rutas, layout, fallos, informe) -> List[Path]:
    config = chunk.ChunkConfig()
    tokenizer = Tokenizer.from_pretrained(config.modelo_tokens)
    ok = []
    for pdf in pdfs:
        try:
            r = chunk.procesar_archivo(rutas["bloques"] / f"{pdf.stem}.jsonl",
                                       rutas["fragmentos"], config, tokenizer)
        except Exception as e:
            logger.exception("chunk falló en %s", pdf.name)
            fallos[pdf.name] = f"chunk: {e}"
            continue
        if r is None:
            fallos[pdf.name] = "chunk: sin 'version' en su YAML o sin bloques"
        elif r["ids_repetidos"]:
            fallos[pdf.name] = f"chunk: {r['ids_repetidos']} ids repetidos"
        else:
            informe.setdefault(pdf.name, {})["fragmentos"] = r["fragmentos"]
            ok.append(pdf)
    return ok


FUNCIONES = {"explore": paso_explore, "extract": paso_extract,
             "verify": paso_verify, "chunk": paso_chunk}


def ejecutar(nombre: Optional[str] = None, desde: str = "explore",
             forzar: bool = False, verificar: bool = True) -> int:
    rutas = rutas_datos()
    if not rutas["pdf"].is_dir():
        logger.error("No existe %s: copia allí los PDF (no se versionan por copyright)", rutas["pdf"])
        return 1
    pdfs = listar_pdfs(rutas["pdf"], nombre)
    if not pdfs:
        logger.error("No hay PDF que procesar en %s%s", rutas["pdf"],
                     f" con el nombre '{nombre}'" if nombre else "")
        return 1

    layout = LayoutConfig(forzar=forzar)
    fallos: Dict[str, str] = {}
    informe: Dict[str, Dict[str, Any]] = {}

    for paso in PASOS[PASOS.index(desde):]:
        if paso == "verify" and not verificar:
            continue
        logger.info("=== %s (%d PDF) ===", paso, len(pdfs))
        pdfs = FUNCIONES[paso](pdfs, rutas, layout, fallos, informe)
        if not pdfs:
            break

    for pdf, datos in sorted(informe.items()):
        logger.info("%s: %s", pdf, datos)
    for pdf, motivo in sorted(fallos.items()):
        logger.error("FALLO %s -> %s", pdf, motivo)
    logger.info("Completados %d PDF, %d con fallos", len(pdfs), len(fallos))
    return 1 if fallos else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta completa: PDF -> fragmentos.")
    parser.add_argument("--pdf", help="Nombre del PDF sin extensión; por defecto, todos.")
    parser.add_argument("--desde", choices=PASOS, default="explore",
                        help="Paso desde el que empezar (los anteriores deben estar hechos).")
    parser.add_argument("--forzar", action="store_true",
                        help="Repite la exploración aunque el YAML ya exista y el PDF no haya cambiado.")
    parser.add_argument("--sin-verificar", action="store_true", help="Omite el paso verify.")
    args = parser.parse_args()
    sys.exit(ejecutar(args.pdf, args.desde, args.forzar, not args.sin_verificar))


if __name__ == "__main__":
    main()