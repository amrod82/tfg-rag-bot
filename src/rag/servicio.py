"""
Núcleo del asistente: ejecuta el RAG completo para una pregunta y guarda el registro.

Lo usan las dos interfaces, rag.cli (línea de comandos) y bot.bot (Telegram).
"""
import json
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, Optional

from embeddings.config import RagConfig
from ingest.config import ruta_raiz

DESTINO_LOG = "data/logs/consultas.jsonl"


@contextmanager
def etapa(tiempos: Dict[str, float], nombre: str) -> Iterator[None]:
    """Guarda en tiempos[nombre] los segundos que tarda el bloque 'with'."""
    inicio = time.perf_counter()
    try:
        yield
    finally:
        # Se suma: con la traducción, embedding, búsqueda y rerank se hacen dos veces (T13)
        tiempos[nombre] = round(tiempos.get(nombre, 0.0) + time.perf_counter() - inicio, 4)


def guardar_registro(registro: Dict[str, Any], destino: str = DESTINO_LOG) -> None:
    """Añade la consulta como una línea JSON al log (RF10)."""
    ruta = ruta_raiz() / destino
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def responder(pregunta: str, config: RagConfig, idioma: str = "es", filtro=None) -> Dict[str, Any]:
    """Ejecuta el RAG completo y devuelve el registro de la consulta (resultado + trazas + tiempos)."""
    # Importaciones pesadas aquí: "python -m rag.cli --help" y los tests no cargan torch.
    from embeddings.qdrant import obtener_cliente
    from rag.generar import generar
    from rag.prompt import construir_mensajes
    from rag.recuperacion import buscar, cargar_modelo, codificar_pregunta, fusionar, seleccionar, reordenar
    from rag.traducir import traducir
    from rag.validar import sin_informacion, validar

    tiempos: Dict[str, float] = {}
    llm: Optional[Dict[str, Any]] = None
    mapa: Dict[str, str] = {}

    with etapa(tiempos, "total"):
        with etapa(tiempos, "carga_embeddings"):       # solo cuesta en la primera consulta del proceso
            modelo = cargar_modelo(config)
        
        with etapa(tiempos, "traduccion"):              # al idioma de los documentos (T13)
            traducida = traducir(pregunta, idioma, config)
        consultas = [pregunta] if traducida == pregunta else [pregunta, traducida]

        listas = []
        for consulta in consultas:                      # se busca con la pregunta y con su traducción
            with etapa(tiempos, "embedding"):
                vector = codificar_pregunta(consulta, modelo, config)
            with etapa(tiempos, "busqueda"):
                lista = buscar(vector, obtener_cliente(), config, filtro)
            if config.reranker.activo:
                with etapa(tiempos, "rerank"):      # la primera vez incluye la carga del modelo
                    lista = reordenar(consulta, lista, config)
            listas.append(lista)
        candidatos = fusionar(listas, config.reranker.rrf_k)

        # El umbral se calibró sobre la puntuación del reranker (eval.umbral); sin reranker, sobre el coseno.
        campo = "score_rerank" if config.reranker.activo else "score"
        fragmentos = seleccionar(candidatos, config.recuperacion.top_k, config.recuperacion.umbral, campo)

        if not fragmentos:                              # por debajo del umbral devuelve RF6 sin llamar al LLM
            resultado = sin_informacion("umbral", idioma=idioma)
        else:
            with etapa(tiempos, "prompt"):
                mensajes, mapa = construir_mensajes(pregunta, fragmentos, idioma)
            with etapa(tiempos, "llm"):
                llm = generar(mensajes, mapa, config)
            with etapa(tiempos, "validacion"):
                resultado = validar(llm["contenido"], mapa, fragmentos, idioma)

    return {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "pregunta": pregunta,
        "traducida": traducida,
        "idioma": idioma,
        "modelo_llm": config.llm.modelo,
        "modelo_embeddings": config.embeddings.modelo,
        "top_k": config.recuperacion.top_k,
        "candidatos": [{"id": c["id"], "score": round(c["score"], 4),
                        "score_rerank": round(c["score_rerank"], 4) if "score_rerank" in c else None,
                        "score_rrf": round(c["score_rrf"], 5) if "score_rrf" in c else None,
                        "documento": c["documento"], "pagina_inicio": c["pagina_inicio"],
                        "seccion_txt": c["seccion_txt"]}
                       for c in candidatos],
        "mapa": mapa,
        "contenido_llm": llm["contenido"] if llm else None,
        "resultado": resultado,
        "tiempos": tiempos,                                   # medidos en el cliente, en segundos
        "tiempos_ollama": {k: v for k, v in llm.items() if k != "contenido"} if llm else None,
    }
