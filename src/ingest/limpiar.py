"""
Borra lo que genera la ingesta para poder repetirla desde cero tras una corrección.

Uso: tfg-clean [--pdf NOMBRE] [--desde PASO] [--con-config] [--si]

Sin --si solo muestra lo que borraría. Con --si lo borra.

Por defecto actúa sobre data/exploracion, data/bloques, data/verificacion y
data/fragmentos (las carpetas se conservan, se vacían). Nunca toca data/pdf,
data/eval, config/corpus/<corpus>/documentos.yaml, config/rag.yaml ni config/corpus/<corpus>/ingest/override/.

Con --con-config borra también los YAML que explore.py deja en config/corpus/<corpus>/ingest/
(solo los que empiezan por su cabecera "# Generado por explore.py"). Sin ellos,
explore vuelve a analizar los PDF aunque no hayan cambiado, igual que con
tfg-ingest --forzar.
"""
import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

from ingest.config import ruta_raiz
from ingest.pipeline import PASOS, rutas_datos
from ingest.utils import configurar_logging
from ingest.corpus import corpus_activo, todos_los_corpus

configurar_logging()
logger = logging.getLogger(__name__)

# Qué deja cada paso: carpeta de rutas_datos(), patrón por PDF y resúmenes comunes a todos.
SALIDAS: Dict[str, Dict] = {
    "explore": {"carpeta": "exploracion", "por_pdf": "{stem}", "comunes": ["resumen_general.md"]},
    "extract": {"carpeta": "bloques", "por_pdf": "{stem}.jsonl", "comunes": []},
    "verify": {"carpeta": "verificacion", "por_pdf": "{stem}", "comunes": ["informe_general.md"]},
    "chunk": {"carpeta": "fragmentos", "por_pdf": "{stem}.jsonl", "comunes": []},
}

CABECERA_EXPLORE = "# Generado por explore.py"


class RutaProhibida(Exception):
    """Una ruta a borrar cae fuera de las salidas de la ingesta."""


def _stem(pdf: str) -> str:
    """Acepta "Nombre" o "Nombre.pdf"."""
    return pdf[:-4] if pdf.lower().endswith(".pdf") else pdf


def _es_yaml_generado(ruta: Path) -> bool:
    try:
        with ruta.open(encoding="utf-8") as f:
            return f.readline().startswith(CABECERA_EXPLORE)
    except OSError:
        return False


def objetivos(pdf: Optional[str] = None, desde: str = PASOS[0],
              con_config: bool = False) -> Dict[str, List[Path]]:
    """
    Calcula qué se borraría, sin borrar nada.

    Los nombres salen de lo que hay en las carpetas de salida, no de data/pdf, así
    que también se incluyen las salidas huérfanas de PDF que ya no existen.

    Args:
        pdf (str | None): PDF concreto (con o sin .pdf); None para todos.
        desde (str): Paso desde el que se borra; los anteriores se conservan.
        con_config (bool): Incluir los YAML generados de config/corpus/<corpus>/ingest (solo si se borra explore).

    Returns:
        Dict[str, List[Path]]: Rutas existentes por paso, ordenadas. "config" aparte.
    """
    rutas = rutas_datos()
    stem = _stem(pdf) if pdf else None
    resultado: Dict[str, List[Path]] = {}

    for paso in PASOS[PASOS.index(desde):]:
        salida = SALIDAS[paso]
        carpeta = rutas[salida["carpeta"]]
        if not carpeta.is_dir():
            resultado[paso] = []
            continue
        if stem is None:
            candidatos = list(carpeta.iterdir())   # por PDF, huérfanos y resúmenes generales
        else:
            # Los resúmenes generales cubren todos los PDF: con --pdf se conservan.
            candidatos = [carpeta / salida["por_pdf"].format(stem=stem)]
        resultado[paso] = sorted(c for c in candidatos if c.exists())

    if con_config and desde == PASOS[0]:
        config = ruta_raiz() / corpus_activo().ingest
        candidatos = sorted(config.glob("*.yaml")) if stem is None else [config / f"{stem}.yaml"]
        resultado["config"] = [c for c in candidatos if c.is_file() and _es_yaml_generado(c)]

    return resultado


def comprobar(rutas: List[Path]) -> None:
    """
        Salvaguarda: lanza RutaProhibida si alguna ruta no es una salida de la ingesta del corpus activo.

        Permitido: lo que esté bajo la carpeta de datos o la de ingest del corpus activo
        (por ejemplo data/ y config/corpus/<corpus>/ingest/ con tow; data/mansiones/ y config/corpus/mansiones/ingest/ con mansiones).
        Prohibido: los PDF (pdf/), la evaluación (eval/), los override de maquetación (override/),
        documentos.yaml, rag.yaml, las propias carpetas raíz y los datos de cualquier otro corpus que
        quede dentro de la carpeta del activo (data/mansiones/ cuando el activo es tow).
    """
    raiz = ruta_raiz().resolve()
    corpus = corpus_activo()
    datos, ingest = raiz / corpus.datos, raiz / corpus.ingest

    otros = [raiz / c.datos for c in todos_los_corpus()
         if c.clave != corpus.clave and not datos.is_relative_to(raiz / c.datos)]
    prohibidas = [datos / "pdf", datos / "eval", ingest / "override", *otros]
    raices = {datos, ingest, *(p.resolve() for p in rutas_datos().values())}

    for ruta in rutas:
        r = ruta.resolve()
        dentro = r.is_relative_to(datos) or r.is_relative_to(ingest)
        if (not dentro or r in raices or r.name in ("documentos.yaml", "rag.yaml")
                or any(r == p or r.is_relative_to(p) for p in prohibidas)):
            raise RutaProhibida(f"No se borra {ruta}: no es una salida de la ingesta")


def borrar(rutas: List[Path]) -> None:
    for ruta in rutas:
        if ruta.is_dir() and not ruta.is_symlink():
            shutil.rmtree(ruta)
        else:
            ruta.unlink(missing_ok=True)


def ejecutar(pdf: Optional[str] = None, desde: str = PASOS[0],
             con_config: bool = False, si: bool = False) -> int:
    """Lista (o borra, con si=True) las salidas. Devuelve el código de salida."""
    raiz = ruta_raiz()
    por_paso = objetivos(pdf, desde, con_config)
    todas = [r for rutas in por_paso.values() for r in rutas]

    try:
        comprobar(todas)
    except RutaProhibida as e:
        logger.error("%s. No se ha borrado nada.", e)
        return 1

    if not todas:
        logger.info("No hay nada que borrar")
        return 0

    verbo = "Borrando" if si else "Se borraría"
    for paso, rutas in por_paso.items():
        for ruta in rutas:
            logger.info("%s [%s] %s%s", verbo, paso, ruta.relative_to(raiz), "/" if ruta.is_dir() else "")

    if si:
        borrar(todas)
    resumen = ", ".join(f"{paso}: {len(rutas)}" for paso, rutas in por_paso.items())
    if si:
        logger.info("Borrados %d elementos (%s)", len(todas), resumen)
    else:
        logger.info("Vista previa: %d elementos (%s). No se ha borrado nada; repite con --si para borrar.",
                    len(todas), resumen)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Borra las salidas de la ingesta. Sin --si solo muestra lo que borraría.")
    parser.add_argument("--pdf", help="Nombre del PDF, con o sin .pdf; por defecto, todos.")
    parser.add_argument("--desde", choices=PASOS, default=PASOS[0],
                        help="Borra lo de este paso y los siguientes; los anteriores se conservan.")
    parser.add_argument("--con-config", action="store_true",
                        help="Borra también los YAML generados por explore en config/corpus/<corpus>/ingest (nunca los override).")
    parser.add_argument("--si", action="store_true", help="Borra de verdad (sin esto, solo vista previa).")
    args = parser.parse_args()
    sys.exit(ejecutar(args.pdf, args.desde, args.con_config, args.si))


if __name__ == "__main__":
    main()
