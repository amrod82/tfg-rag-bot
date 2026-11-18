from sentence_transformers import SentenceTransformer
import torch
from pathlib import Path
import json
import logging
from typing import Any, List, Dict
from datetime import datetime
from qdrant_client import models

from ingest.config import ruta_raiz
from ingest.utils import configurar_logging, id_fragmento

from embeddings.qdrant import obtener_cliente, subir_puntos
from embeddings.config import cargar_config_rag

 
configurar_logging()
logger = logging.getLogger(__name__)

CAMPOS_PAYLOAD = ("documento", "version", "tipo_documento", "tipo", "tiene_tabla",
                "seccion", "seccion_txt", "pagina_inicio", "pagina_fin",
                "orden_inicio", "orden_fin", "n_tokens", "texto")


def crear_embeddings(
        ruta: Path, 
        lista_embeddings: List[Dict[str, Any]], 
        embedding_model: SentenceTransformer, 
        fecha: str) -> List[Dict[str, Any]]:
    
    config = cargar_config_rag().embeddings
    
    with ruta.open(encoding="utf-8") as f:        
        fragmentos = [json.loads(linea) for linea in f if linea.strip()]

        textos = [frag["texto_embed"] for frag in fragmentos]
        vectores = embedding_model.encode(
            textos,
            batch_size=config.batch_size, 
            normalize_embeddings=config.normalizar, 
            show_progress_bar=False,
            device=config.dispositivo
        )

        for fragmento, vector in zip(fragmentos, vectores):
            
            punto = {k: fragmento[k] for k in CAMPOS_PAYLOAD}
            punto["id"] = fragmento["id"]
            punto["vector"] = vector
            punto["fecha"] = fecha
            punto["modelo_embeddings"] = config.modelo

            lista_embeddings.append(punto)

    return lista_embeddings

        
def main() -> None:
    config = cargar_config_rag()

    embedding_model = SentenceTransformer(
        config.embeddings.modelo, 
        device=config.embeddings.dispositivo,
        model_kwargs={
            "torch_dtype": getattr(torch, config.embeddings.dtype), 
            "attn_implementation": config.embeddings.attn_implementation
            }
    )

    origen = ruta_raiz() / "data/fragmentos"
    rutas = sorted(origen.glob("*.jsonl"))

    lista_embeddings = list()    
    now = (datetime.now().isoformat(timespec="seconds"))    

    for ruta in rutas:
        lista_embeddings = crear_embeddings(ruta, lista_embeddings, embedding_model, now)

    qdrant = obtener_cliente()

    subir_puntos(lista_embeddings, qdrant)

    total = qdrant.count(config.qdrant.coleccion, exact=True).count
    esperados = len({e["id"] for e in lista_embeddings})
    if total != esperados:
        logger.warning(f"AVISO: Qdrant tiene {total} puntos y se esperaban {esperados}")
    else:
        logger.info("Qdrant está correctamente indexado")

    pregunta = "¿Una unidad que carga puede pivotar?"
    vector = embedding_model.encode(pregunta, normalize_embeddings=True).tolist()

    res = qdrant.query_points(collection_name="tow-rag-bot", query=vector,
                            limit=5, with_payload=True)
    for p in res.points:
        print(f"{p.score:.3f}  p.{p.payload['pagina_inicio']}  "
            f"{p.payload['seccion_txt']}  | {p.payload['texto']}")


if __name__ == "__main__":
    main()