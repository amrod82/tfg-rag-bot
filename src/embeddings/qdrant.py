import os
from functools import cache
from typing import Any, List, Dict

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from embeddings.config import cargar_config_rag
from ingest.config import ruta_raiz

load_dotenv(ruta_raiz() / ".env")

CAMPOS = {
    "documento": models.PayloadSchemaType.KEYWORD,
    "version": models.PayloadSchemaType.KEYWORD,
    "tipo": models.PayloadSchemaType.KEYWORD,
    "tipo_documento": models.PayloadSchemaType.KEYWORD,
    "seccion": models.PayloadSchemaType.KEYWORD,
    "seccion_txt": models.PayloadSchemaType.KEYWORD,
    "modelo_embeddings": models.PayloadSchemaType.KEYWORD,
    "pagina_inicio": models.PayloadSchemaType.INTEGER,
    "pagina_fin": models.PayloadSchemaType.INTEGER,
    "orden_inicio": models.PayloadSchemaType.INTEGER,
    "orden_fin": models.PayloadSchemaType.INTEGER,
    "n_tokens": models.PayloadSchemaType.INTEGER,
    "tiene_tabla": models.PayloadSchemaType.BOOL,
    "texto": models.PayloadSchemaType.TEXT,
    "fecha": models.PayloadSchemaType.DATETIME,
}


@cache
def obtener_cliente() -> QdrantClient:
    config = cargar_config_rag()
    qdrant = QdrantClient(url=config.qdrant.url, api_key=os.environ["QDRANT_API_KEY"])
    _asegurar_coleccion(qdrant)
    return qdrant


def _asegurar_coleccion(qdrant: QdrantClient) -> None:
    config = cargar_config_rag()
    nombre = config.qdrant.coleccion
    dimension = config.embeddings.dimension

    if qdrant.collection_exists(nombre):
        actual = qdrant.get_collection(nombre).config.params.vectors.size
        if actual != dimension:
            raise ValueError(
                f"La colección {nombre} tiene vectores de {actual} y config/rag.yaml dice {dimension}. "
                "Cambia 'coleccion' en el corpus (config/corpus/<corpus>.yaml) o borra la colección y reindexa."
            )
        return

    qdrant.create_collection(
        collection_name=nombre,
        vectors_config=models.VectorParams(
            size=dimension,
            distance=models.Distance[config.qdrant.distancia.upper()],
        ),
    )

    for k, v in CAMPOS.items():
        qdrant.create_payload_index(
            collection_name=nombre, 
            field_name=k,
            field_schema=v
        )


def crear_puntos(lista_embeddings: List[Dict[str, Any]]) -> List[models.PointStruct]:
    excluir = {"id", "vector", "texto_embed"}

    return [
        models.PointStruct(
            id=emb["id"],
            vector=emb["vector"].astype("float32").tolist(),
            payload={k: v for k, v in emb.items() if k not in excluir},
        )
        for emb in lista_embeddings
    ]

def subir_puntos(lista_embeddings: List[Dict[str, Any]], qdrant: QdrantClient) -> None:
    config = cargar_config_rag()
    nombre = config.qdrant.coleccion

    documentos = {embedding["documento"] for embedding in lista_embeddings}
    for documento in documentos:
        qdrant.delete(
            collection_name=nombre,
            points_selector=
                models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="documento", match=models.MatchValue(value=documento)),
            ])),
            wait=True,
        )

    qdrant.upload_points(
        nombre, 
        points=crear_puntos(lista_embeddings), 
        batch_size=64, 
        wait=True
    )