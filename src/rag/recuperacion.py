from embeddings.config import cargar_config_rag, RagConfig
from functools import cache
from typing import TYPE_CHECKING
from typing import Any, Dict, List, Optional
from embeddings.qdrant import obtener_cliente
from qdrant_client import models

if TYPE_CHECKING:
    # Solo lo leen el editor y los comprobadores de tipos; en ejecución no se importa.
    from sentence_transformers import SentenceTransformer, CrossEncoder

CAMPOS_FRAGMENTO = ("documento", "tipo_documento", "seccion_txt",
                    "pagina_inicio", "pagina_fin", "texto")

@cache
def cargar_modelo(config: RagConfig) -> "SentenceTransformer":
    """ Carga el modelo de embeddings. """
    import torch
    from sentence_transformers import SentenceTransformer

    modelo = SentenceTransformer(
        config.embeddings.modelo,
        device=config.embeddings.dispositivo,
        model_kwargs={
            "torch_dtype": getattr(torch, config.embeddings.dtype),
            "attn_implementation": config.embeddings.attn_implementation,
        },
    )
    return modelo


@cache
def cargar_reranker(config: RagConfig) -> "CrossEncoder":
    """ Carga el modelo de reranker. """
    from sentence_transformers import CrossEncoder

    modelo = CrossEncoder(
        config.reranker.modelo,
        device= config.reranker.dispositivo
    )

    return modelo


def codificar_pregunta(pregunta: str, modelo: "SentenceTransformer", config: RagConfig) -> List[float]:
    return modelo.encode(
                [pregunta],
                batch_size=config.embeddings.batch_size,
                normalize_embeddings=config.embeddings.normalizar,
                show_progress_bar=False,
            )[0].tolist()


def buscar(vector, qdrant, config: RagConfig) -> List[Dict[str, Any]]:
    """ Busca los n documentos más similares al vector dado en Qdrant. """
    res = qdrant.query_points(
        config.qdrant.coleccion,
        query=vector,
        limit=config.recuperacion.candidatos,
        with_payload=list(CAMPOS_FRAGMENTO),
    )

    return a_fragmentos(res.points)


def a_fragmentos(points: list) -> List[Dict[str, Any]]:
    """Convierte los ScoredPoint de Qdrant en dicts planos (id, score y campos del payload)."""
    return [
        {"id": str(p.id), "score": p.score, **{c: p.payload.get(c) for c in CAMPOS_FRAGMENTO}}
        for p in points
    ]


def seleccionar(fragmentos: List[Dict[str, Any]], k: int,
                umbral: Optional[float] = None) -> List[Dict[str, Any]]:
    """
    Top k de los candidatos (ya vienen ordenados por score).
    Si hay umbral y el mejor no lo alcanza, devuelve [] -> el CLI responderá RF6 sin llamar al LLM.
    """
    if not fragmentos:
        return []
    if umbral is not None and fragmentos[0]["score"] < umbral:
        return []
    return fragmentos[:k]

def reordenar(pregunta: str, fragmentos: List[Dict[str, Any]], config: RagConfig) -> List[Dict[str, Any]]:
    """Reordena los candidatos con el cross-encoder; guarda su puntuación en score_rerank."""
    if not fragmentos:
        return []
    
    modelo = cargar_reranker(config)

    textos = [f"{f['seccion_txt']}\n\n{f['texto']}" if f.get("seccion_txt") else f["texto"]
              for f in fragmentos]
    puntuaciones = modelo.predict([(pregunta, t) for t in textos], show_progress_bar=False)
    pares = sorted(zip(puntuaciones, fragmentos), key=lambda par: par[0], reverse=True)
    return [{**f, "score_rerank": float(p)} for p, f in pares]


def main() -> None:    
    config = cargar_config_rag()

    modelo = cargar_modelo(config)   

    pregunta = "¿...?"
    pregunta_codificada = codificar_pregunta(pregunta, modelo, config)

    print(len(pregunta_codificada))

    qdrant = obtener_cliente()
    resultados = buscar(pregunta_codificada, qdrant, config)

    # seleccionar(resultados, config.recuperacion.top_k, config.recuperacion.umbral)
    print(seleccionar(resultados, config.recuperacion.top_k, config.recuperacion.umbral))
    

if __name__ == "__main__":
    main()