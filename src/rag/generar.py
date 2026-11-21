from pydantic import BaseModel, Field
from typing import List, Dict, Any
from embeddings.config import cargar_config_rag, RagConfig
from embeddings.qdrant import obtener_cliente
from rag.recuperacion import cargar_modelo, codificar_pregunta, buscar, seleccionar
from rag.prompt import construir_mensajes

from ollama import Client

class RespuestaReglas(BaseModel):
    respuesta: str = Field(description="Respuesta basada en los fragmentos o la frase exacta RF6. Respuesta en frases completas que nombren la unidad o regla y el valor, nunca solo un número.")
    citas: list[str] = Field(description="Etiquetas de los fragmentos usados, ej. ['F1', 'F3'].")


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

def main() -> None:
    config = cargar_config_rag()
    pregunta = "¿Cuántas heridas adicionales tiene un general cuando está montado en un dragón del caos?"

    vector = codificar_pregunta(pregunta, cargar_modelo(config), config)          # paso 2
    candidatos = buscar(vector, obtener_cliente(), config)                        # paso 2 (20)
    fragmentos = seleccionar(candidatos, config.recuperacion.top_k,
                            config.recuperacion.umbral)                         # paso 2 (5)

    mensajes, mapa = construir_mensajes(pregunta, fragmentos)    
    
    for etiqueta, frag in zip(mapa, fragmentos):
        print(etiqueta, round(frag["score"], 3), frag["documento"], frag["pagina_inicio"], frag["seccion_txt"])
                     # paso 3
    resultado = generar(mensajes, mapa, config)      

    print(pregunta)
    print("----------------------------------")
    print(resultado)

if __name__ == "__main__":
    main()