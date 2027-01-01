"""
Prepara el arranque del bot en Docker: modelo de Ollama, ingesta e indexado.

Lo ejecuta el servicio "preparar" de docker-compose.prod.yml antes de arrancar el bot.
Cada paso se salta si ya está hecho, así que un "docker compose up -d" posterior tarda segundos.

1. Descarga en Ollama el modelo de llm.modelo definido en config/rag.yaml si no está.
2. Si Qdrant ya tiene exactamente los fragmentos de data/fragmentos, termina.
3. Si falta el fragmento de algún PDF de data/pdf, ejecuta tfg-ingest.
4. Ejecuta tfg-embeddings y comprueba que Qdrant tiene todos los fragmentos.

Sale con código distinto de 0 si algo falla y compose no arranca el bot.
Con FORZAR_INDEXADO=1 repite la ingesta y el indexado aunque ya estén hechos.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import ollama
from qdrant_client import QdrantClient

from embeddings.config import cargar_config_rag
from ingest.corpus import corpus_activo, ruta_datos

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("preparar")


def descargar_modelo(host: str, modelo: str) -> None:
    cliente = ollama.Client(host=host)
    instalados = {m.model for m in cliente.list().models}
    if modelo in instalados or f"{modelo}:latest" in instalados:
        logger.info("Ollama ya tiene %s", modelo)
        return
    logger.info("Descargando %s en Ollama (varios GB, solo la primera vez)...", modelo)
    cliente.pull(modelo)
    logger.info("%s descargado", modelo)


def ids_fragmentos(carpeta: Path) -> set:
    ids = set()
    for ruta in sorted(carpeta.glob("*.jsonl")):
        with ruta.open(encoding="utf-8") as f:
            ids.update(json.loads(linea)["id"] for linea in f if linea.strip())
    return ids


def puntos_en_qdrant(url: str, coleccion: str) -> int:
    qdrant = QdrantClient(url=url, api_key=os.environ["QDRANT_API_KEY"])
    if not qdrant.collection_exists(coleccion):
        return 0
    return qdrant.count(coleccion, exact=True).count


def ejecutar(*orden: str) -> None:
    logger.info("Ejecutando %s", " ".join(orden))
    resultado = subprocess.run(orden)
    if resultado.returncode != 0:
        logger.error("%s terminó con código %d", orden[0], resultado.returncode)
        sys.exit(resultado.returncode)


def main() -> None:
    config = cargar_config_rag()
    forzar = os.getenv("FORZAR_INDEXADO", "0") == "1"
    logger.info("Corpus: %s (colección %s)", corpus_activo().nombre, config.qdrant.coleccion)

    descargar_modelo(config.llm.host, config.llm.modelo)

    carpeta_fragmentos = ruta_datos("fragmentos")
    esperados = len(ids_fragmentos(carpeta_fragmentos))
    actuales = puntos_en_qdrant(config.qdrant.url, config.qdrant.coleccion)
    if not forzar and esperados and actuales == esperados:
        logger.info("Qdrant ya tiene los %d fragmentos: no hace falta ingesta ni indexado", actuales)
        return

    pdfs = sorted(ruta_datos("pdf").glob("*.pdf"))
    if not pdfs:
        logger.error("No hay PDF en data/pdf y el índice no está completo (%d de %d puntos). "
                     "Copia los PDF de reglas a data/pdf/ y vuelve a lanzar docker compose up -d.",
                     actuales, esperados)
        sys.exit(1)

    hechos = {r.stem for r in carpeta_fragmentos.glob("*.jsonl")}
    if forzar or any(p.stem not in hechos for p in pdfs):
        ejecutar("tfg-ingest", *(["--forzar"] if forzar else []))
    else:
        logger.info("Los %d PDF ya tienen fragmentos: se salta la ingesta", len(pdfs))

    ejecutar("tfg-embeddings")

    esperados = len(ids_fragmentos(carpeta_fragmentos))
    actuales = puntos_en_qdrant(config.qdrant.url, config.qdrant.coleccion)
    if actuales != esperados:
        logger.error("Qdrant tiene %d puntos y hay %d fragmentos", actuales, esperados)
        sys.exit(1)
    logger.info("Índice listo: %d fragmentos en Qdrant", actuales)


if __name__ == "__main__":
    main()
