from typing import Any, Dict, List

from ollama import Client

from embeddings.config import RagConfig
from rag.esquema import RespuestaReglas


def esquema(etiquetas: list[str]) -> dict:
    """JSON Schema de Respuesta con las citas limitadas a las etiquetas de este prompt."""
    s = RespuestaReglas.model_json_schema()      # dict nuevo en cada llamada que se puede modificar
    if etiquetas:                          # enum vacío sería un esquema inválido
        s["properties"]["citas"]["items"]["enum"] = etiquetas
    return s


def generar(mensajes: List[Dict[str, Any]], mapa: Dict[str, Any], config: RagConfig) -> Dict[str, Any]:
    cliente = Client(host=config.llm.host)

    response = cliente.chat(
        config.llm.modelo, 
        messages=mensajes,
        format=esquema(list(mapa)),
        options={
            "temperature": config.llm.temperatura,
            "num_ctx": config.llm.num_ctx,
            "seed": config.llm.seed,
        },
        keep_alive=config.llm.keep_alive,
        )

    ns = 1e9
    return {
        "contenido": response.message.content,
        "modelo": config.llm.modelo,
        "t_total": response.total_duration / ns,
        "t_carga": response.load_duration / ns,              # >0 solo en frío
        "t_prompt": response.prompt_eval_duration / ns,
        "t_generacion": response.eval_duration / ns,
        "tokens_prompt": response.prompt_eval_count,
        "tokens_respuesta": response.eval_count,
        "tokens_por_s": response.eval_count / (response.eval_duration / ns),
    }
