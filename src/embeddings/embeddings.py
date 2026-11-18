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

 
configurar_logging()
logger = logging.getLogger(__name__)


def crear_embeddings(ruta: Path, lista_embeddings: List[Dict[str, Any]], embedding_model: SentenceTransformer) -> List[Dict[str, Any]]:
    with ruta.open(encoding="utf-8") as f:
        
        fragmentos = [json.loads(linea) for linea in f if linea.strip()]

        for f in fragmentos:
            lista_embeddings.append(
                {
                    "id": f["id"],
                    "vector": embedding_model.encode(f["texto_embed"],
                        batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                    "documento": f["documento"],
                    "version": f["version"],
                    "n_tokens": f["n_tokens"],
                    "seccion": f["seccion"],
                    "seccion_txt": f["seccion_txt"],
                    "pagina_inicio": f["pagina_inicio"],
                    "pagina_fin": f["pagina_fin"],
                    "tiene_tabla": f["tiene_tabla"],
                    "orden_inicio": f["orden_inicio"],
                    "orden_fin": f["orden_fin"],
                    "tipo": f["tipo"],
                    "texto": f["texto"],
                    "fecha": (datetime.now().isoformat(timespec="seconds")),
                    "modelo_embeddings": "BAAI/bge-m3"
                }
            )

    return lista_embeddings


def embedding_a_punto(fragmento: Dict[str, Any]) -> models.PointStruct:
    # id y embedding no van en el payload porque ya son el id y el vector.
    # texto_embed tampoco porque es seccion_txt + texto, y ambos ya están.
    FUERA_DEL_PAYLOAD = {"id", "vector", "texto_embed"}

    return models.PointStruct(
        id = fragmento["id"],
        vector = fragmento["vector"].astype("float32").tolist(),   # numpy → lista de floats
        payload={k: v for k, v in fragmento.items() if k not in FUERA_DEL_PAYLOAD},
    )

        
def main() -> None:
    embedding_model = SentenceTransformer(
        "BAAI/bge-m3", 
        device="cuda",
        model_kwargs={"torch_dtype": torch.float32, "attn_implementation": "sdpa"}
    )
    origen = ruta_raiz() / "data/fragmentos"
    rutas = sorted(origen.glob("*.jsonl"))

    lista_embeddings = list()

    for ruta in rutas:
        lista_embeddings = crear_embeddings(ruta, lista_embeddings, embedding_model)

    qdrant = obtener_cliente()

    subir_puntos(lista_embeddings, qdrant)

    pregunta = "As mentioned previously, all models have a troop type. These, along with the type of formation units of such models adopt, determine how they function throughout the rules"
    vector = embedding_model.encode(pregunta, normalize_embeddings=True).tolist()

    res = qdrant.query_points(collection_name="tow-rag-bot", query=vector,
                            limit=5, with_payload=True)
    for p in res.points:
        print(f"{p.score:.3f}  p.{p.payload['pagina_inicio']}  "
            f"{p.payload['seccion_txt']}  | {p.payload['texto'][:80]}")


if __name__ == "__main__":
    main()