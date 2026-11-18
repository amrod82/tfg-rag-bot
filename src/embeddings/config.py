import os
from dataclasses import dataclass
from functools import cache

import yaml

from ingest.config import ruta_raiz


@dataclass(frozen=True)
class EmbeddingsConfig:
    modelo: str
    dimension: int
    dispositivo: str = "cuda"
    dtype: str = "float32"
    attn_implementation: str = "sdpa"
    batch_size: int = 32
    normalizar: bool = True


@dataclass(frozen=True)
class QdrantConfig:
    url: str
    coleccion: str
    distancia: str = "cosine"


@dataclass(frozen=True)
class RagConfig:
    embeddings: EmbeddingsConfig
    qdrant: QdrantConfig


@cache
def cargar_config_rag(archivo: str = "config/rag.yaml") -> RagConfig:
    """Lee config/rag.yaml una sola vez. QDRANT_URL del entorno sustituye a la URL del fichero."""
    ruta = ruta_raiz() / archivo
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta}")

    datos = yaml.safe_load(ruta.read_text(encoding="utf-8")) or {}
    qdrant = dict(datos["qdrant"])
    qdrant["url"] = os.getenv("QDRANT_URL", qdrant["url"])

    return RagConfig(
        embeddings=EmbeddingsConfig(**datos["embeddings"]),
        qdrant=QdrantConfig(**qdrant),
    )