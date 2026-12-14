import os
from dataclasses import dataclass
from functools import cache
from typing import Optional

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
class LlmConfig:
    modelo: str = "llama3.1:8b"
    host: str = "http://127.0.0.1:11434"
    temperatura: float = 0.1
    num_ctx: int = 8192
    keep_alive: str = "10m"
    seed: int = 42
    max_tokens: int = 1024

@dataclass (frozen=True)
class RecuperacionConfig:
    umbral: Optional[float] = None
    candidatos: int = 20
    top_k: int = 5


@dataclass(frozen=True)
class RerankerConfig:
    activo: bool = False
    modelo: str = "BAAI/bge-reranker-v2-m3"
    dispositivo: str = "cuda"
    candidatos: int = 30      # cuántos pide a Qdrant cuando está activo
    fusion: str = "rrf"       # "rrf" o "ninguna" (solo el reranker)
    rrf_k: int = 60
    dtype: str = "float16"      # para el modelo de reranker, no para los embeddings


@dataclass(frozen=True)
class JuezConfig:
    modelo: str = "qwen2.5:14b-instruct"
    host: str = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class RagConfig:
    embeddings: EmbeddingsConfig
    qdrant: QdrantConfig
    llm: LlmConfig
    recuperacion: RecuperacionConfig
    reranker: RerankerConfig = RerankerConfig()
    juez: JuezConfig = JuezConfig()


@cache
def cargar_config_rag(archivo: str = "config/rag.yaml") -> RagConfig:
    """Lee config/rag.yaml una sola vez. 
    Si existe QDRANT_URL del entorno sustituye a la URL del fichero.
    Si existe OLLAMA_HOST del entorno sustituye a la URL del fichero.
    """
    ruta = ruta_raiz() / archivo
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta}")

    datos = yaml.safe_load(ruta.read_text(encoding="utf-8")) or {}
    qdrant = dict(datos["qdrant"])
    qdrant["url"] = os.getenv("QDRANT_URL", qdrant["url"])

    from ingest.corpus import corpus_activo
    qdrant["coleccion"] = corpus_activo().coleccion

    # Cada juego puede tener su propio umbral, calibrado con eval.umbral, si no, el de este fichero.
    recuperacion = dict(datos["recuperacion"])
    if corpus_activo().umbral is not None:
        recuperacion["umbral"] = corpus_activo().umbral

    llm = dict(datos["llm"])
    llm["host"] = os.getenv("OLLAMA_HOST", llm["host"])

    return RagConfig(
        embeddings=EmbeddingsConfig(**datos["embeddings"]),
        qdrant=QdrantConfig(**qdrant),
        llm=LlmConfig(**llm),
        recuperacion=RecuperacionConfig(**recuperacion),
        reranker=RerankerConfig(**datos.get("reranker", {})),
        juez=JuezConfig(**datos.get("juez", {})),
    )
