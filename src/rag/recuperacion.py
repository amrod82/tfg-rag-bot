from embeddings.config import RagConfig
from functools import cache
from typing import TYPE_CHECKING
from typing import Any, Dict, List, Optional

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
    import torch
    from sentence_transformers import CrossEncoder

    modelo = CrossEncoder(
        config.reranker.modelo,
        device= config.reranker.dispositivo,
        model_kwargs={
            "torch_dtype": getattr(torch, config.reranker.dtype),
        },
    )

    return modelo


def codificar_pregunta(pregunta: str, modelo: "SentenceTransformer", config: RagConfig) -> List[float]:
    return modelo.encode(
                [pregunta],
                batch_size=config.embeddings.batch_size,
                normalize_embeddings=config.embeddings.normalizar,
                show_progress_bar=False,
            )[0].tolist()


def buscar(vector, qdrant, config: RagConfig, filtro=None) -> List[Dict[str, Any]]:
    """Busca en Qdrant los candidatos más similares al vector. 
        Si el reranker está activo usa su mayor numero de candidatos.
    """
    limite = config.reranker.candidatos if config.reranker.activo else config.recuperacion.candidatos
    
    res = qdrant.query_points(
        config.qdrant.coleccion,
        query=vector,
        limit=limite,
        with_payload=list(CAMPOS_FRAGMENTO),
        query_filter=filtro
    )
    return a_fragmentos(res.points)


def a_fragmentos(points: list) -> List[Dict[str, Any]]:
    """Convierte los ScoredPoint de Qdrant en dicts planos (id, score y campos del payload)."""
    return [
        {"id": str(p.id), "score": p.score, **{c: p.payload.get(c) for c in CAMPOS_FRAGMENTO}}
        for p in points
    ]


def seleccionar(fragmentos: List[Dict[str, Any]], k: int,
                umbral: Optional[float] = None, campo: str = "score") -> List[Dict[str, Any]]:
    """
    Top k de los candidatos (ya vienen ordenados).
    Si hay umbral y ningún candidato alcanza en 'campo' ("score" = coseno, "score_rerank" = reranker),
    devuelve [] -> se responde RF6 sin llamar al LLM. Se usa el máximo y no el primero porque, con
    fusión RRF, el primero no tiene por qué ser el de mayor score_rerank.
    """
    if not fragmentos:
        return []
    if umbral is not None and max(f[campo] for f in fragmentos) < umbral:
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
    
    # Rango (desde 1) de cada fragmento según el reranker; i = índice en la lista de entrada.
    orden_rerank = sorted(range(len(fragmentos)), key=lambda i: puntuaciones[i], reverse=True)
    rango_rerank = {i: r for r, i in enumerate(orden_rerank, start=1)}

    resultado = []
    for i, f in enumerate(fragmentos):
        rango_denso = i + 1                     # vienen ordenados por coseno
        rrf = 1 / (config.reranker.rrf_k + rango_denso) + 1 / (config.reranker.rrf_k + rango_rerank[i])
        resultado.append({**f, "score_rerank": float(puntuaciones[i]), "score_rrf": rrf})

    clave = "score_rrf" if config.reranker.fusion == "rrf" else "score_rerank"
    return sorted(resultado, key=lambda f: f[clave], reverse=True)


def fusionar(listas: List[List[Dict[str, Any]]], rrf_k: int) -> List[Dict[str, Any]]:
    """
    Une con RRF las listas de candidatos de varias consultas (la pregunta y su traducción, T13).

    Cada fragmento suma 1 / (rrf_k + puesto) por cada lista en la que aparece, así que sube
    el que sale bien colocado en las dos. Se queda la copia con mayor score_rerank, porque
    con esa puntuación se compara después el umbral.
    """
    if len(listas) == 1:
        return listas[0]

    puntos: Dict[str, float] = {}
    mejor: Dict[str, Dict[str, Any]] = {}
    for lista in listas:
        for puesto, f in enumerate(lista, start=1):
            puntos[f["id"]] = puntos.get(f["id"], 0.0) + 1 / (rrf_k + puesto)
            campo = "score_rerank" if "score_rerank" in f else "score"
            if f["id"] not in mejor or f[campo] > mejor[f["id"]][campo]:
                mejor[f["id"]] = f

    orden = sorted(puntos, key=puntos.get, reverse=True)
    return [{**mejor[i], "score_fusion": puntos[i]} for i in orden]
