"""
Traduce la pregunta al idioma de los documentos antes de buscar (T13).

bge-m3 y el reranker puntúan peor una pregunta en español frente a fragmentos en inglés.
La traducción se combina con la pregunta original (ver servicio.py), porque sola empeora
las preguntas largas del FAQ.
"""
from functools import cache

from ollama import Client

from embeddings.config import RagConfig
from ingest.config import ruta_raiz
from ingest.corpus import corpus_activo
from rag.glosario import cargar_glosario, terminos_en

IDIOMAS = {"es": "Spanish", "en": "English"}

SISTEMA = ("Translate the user's question about the tabletop game {juego} from {origen} into {destino}. "
           "Translate every sentence completely and keep every detail; do not answer or summarise it. "
           "Use the official rule terms given when they apply. "
           "Reply with the translated question only, without quotes or explanations.")


@cache
def pares_del_corpus(ruta: str):
    return cargar_glosario(ruta_raiz() / ruta)


def traducir(pregunta: str, idioma: str, config: RagConfig) -> str:
    """La pregunta en el idioma de los documentos. Si ya está en ese idioma, se devuelve igual."""
    corpus = corpus_activo()
    if idioma == corpus.idioma_documentos:
        return pregunta
    terminos = terminos_en(pregunta, pares_del_corpus(corpus.glosario)) if corpus.glosario else []
    usuario = (f"Official rule terms: {'; '.join(terminos)}\n\n" if terminos else "") + f"Question: {pregunta}"
    sistema = SISTEMA.format(juego=corpus.nombre, origen=IDIOMAS[idioma],
                             destino=IDIOMAS[corpus.idioma_documentos])
    
    respuesta = Client(host=config.llm.host).chat(
        config.llm.modelo,
        messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
        options={"temperature": 0, "seed": config.llm.seed,
                 "num_ctx": config.llm.num_ctx,     # el mismo que generar(). Si cambia, Ollama recarga el modelo
                 "num_predict": 200},
        keep_alive=config.llm.keep_alive,
    )

    traducida = respuesta.message.content.strip().strip('"')
    
    # T13: el LLM a veces resume la pregunta y se salta términos del glosario
    # (p. ej. "dragón del caos" → la traducción pierde "Chaos Dragon").
    # Los que falten se añaden al final, como en ampliar_consulta().
    faltan = [t for t in terminos if t.lower() not in traducida.lower()]
    if faltan:
        traducida = f"{traducida} ({', '.join(faltan)})"
    return traducida