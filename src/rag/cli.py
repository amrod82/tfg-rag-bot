import argparse
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

from embeddings.config import RagConfig, cargar_config_rag
from ingest.config import ruta_raiz

DESTINO_LOG = "data/logs/consultas.jsonl"


@contextmanager
def etapa(tiempos: Dict[str, float], nombre: str) -> Iterator[None]:
    """Guarda en tiempos[nombre] los segundos que tarda el bloque 'with'."""
    inicio = time.perf_counter()
    try:
        yield
    finally:
        tiempos[nombre] = round(time.perf_counter() - inicio, 4)


def aplicar_argumentos(config: RagConfig, modelo: Optional[str], top_k: Optional[int]) -> RagConfig:
    """Config con el modelo y el top_k de la línea de comandos (la original no se toca: es frozen)."""
    if modelo:
        config = replace(config, llm=replace(config.llm, modelo=modelo))
    if top_k:
        config = replace(config, recuperacion=replace(config.recuperacion, top_k=top_k))
    return config


def formatear_cita(cita: Dict[str, Any], max_texto: Optional[int] = None) -> str:
    """'[F1] Ravening Hordes, p. 71 · WARRIORS OF CHAOS ARMY LIST > Chaos Chariots · texto…'

    max_texto limita los caracteres del texto citado (None = entero).
    """
    documento = (cita.get("documento") or "").removesuffix(".pdf")
    inicio, fin = cita.get("pagina_inicio"), cita.get("pagina_fin")
    paginas = f"p. {inicio}" if inicio == fin else f"p. {inicio}–{fin}"
    texto = f"[{cita['etiqueta']}] {documento}, {paginas}"

    if cita.get("seccion_txt"):
        extracto = cita["texto"]
        if max_texto is not None and len(extracto) > max_texto:
            extracto = extracto[:max_texto].rstrip() + "…"
        texto += f" · {cita['seccion_txt']} · {extracto}"
    return texto


def formatear_salida(resultado: Dict[str, Any], max_texto_cita: Optional[int] = None) -> str:
    """Texto que ve el usuario: la respuesta y, si las hay, las fuentes."""
    lineas = [resultado["respuesta"]]
    if resultado["citas"]:
        lineas += ["", "Fuentes:"] + [f"  {formatear_cita(c, max_texto_cita)}" for c in resultado["citas"]]
    return "\n".join(lineas)


def guardar_registro(registro: Dict[str, Any], destino: str = DESTINO_LOG) -> None:
    """Añade la consulta como una línea JSON al log (RF10)."""
    ruta = ruta_raiz() / destino
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def responder(pregunta: str, config: RagConfig, idioma: str = "es") -> Dict[str, Any]:
    """Ejecuta el RAG completo y devuelve el registro de la consulta (resultado + trazas + tiempos)."""
    # Importaciones pesadas aquí: "python -m rag.cli --help" y los tests no cargan torch.
    from embeddings.qdrant import obtener_cliente
    from rag.generar import generar
    from rag.prompt import construir_mensajes
    from rag.recuperacion import buscar, cargar_modelo, codificar_pregunta, seleccionar, reordenar
    from rag.validar import sin_informacion, validar

    tiempos: Dict[str, float] = {}
    llm: Optional[Dict[str, Any]] = None
    mapa: Dict[str, str] = {}

    with etapa(tiempos, "total"):
        with etapa(tiempos, "carga_embeddings"):       # solo cuesta en la primera consulta del proceso
            modelo = cargar_modelo(config)
        
        with etapa(tiempos, "embedding"):
            vector = codificar_pregunta(pregunta, modelo, config)
        
        with etapa(tiempos, "busqueda"):
            candidatos = buscar(vector, obtener_cliente(), config)

        if config.reranker.activo:
            with etapa(tiempos, "rerank"):          # la primera vez incluye la carga del modelo
                candidatos = reordenar(pregunta, candidatos, config)
        fragmentos = seleccionar(candidatos, config.recuperacion.top_k, config.recuperacion.umbral)

        if not fragmentos:                              # por debajo del umbral devuelve RF6 sin llamar al LLM
            resultado = sin_informacion("umbral")
        else:
            with etapa(tiempos, "prompt"):
                mensajes, mapa = construir_mensajes(pregunta, fragmentos, idioma)
            with etapa(tiempos, "llm"):
                llm = generar(mensajes, mapa, config)
            with etapa(tiempos, "validacion"):
                resultado = validar(llm["contenido"], mapa, fragmentos)

    return {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "pregunta": pregunta,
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


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pregunta al asistente de reglas de Warhammer: The Old World.")
    parser.add_argument("pregunta", nargs="+", help="la pregunta (con o sin comillas)")
    parser.add_argument("--idioma", choices=["es", "en"], default="es", help="idioma de la respuesta")
    parser.add_argument("--modelo", help="modelo de Ollama (sustituye a llm.modelo de config/rag.yaml)")
    parser.add_argument("--top-k", type=int, help="fragmentos en el prompt (sustituye a recuperacion.top_k)")
    parser.add_argument("--json", action="store_true", help="imprime el registro completo en JSON")
    parser.add_argument("--sin-log", action="store_true", help="no escribe en data/logs/consultas.jsonl")
    args = parser.parse_args(argv)

    pregunta = " ".join(args.pregunta)
    config = aplicar_argumentos(cargar_config_rag(), args.modelo, args.top_k)

    from ollama import ResponseError
    from qdrant_client.http.exceptions import ResponseHandlingException

    try:
        registro = responder(pregunta, config, args.idioma)
    except ResponseError as e:                       # p. ej. el modelo no está descargado
        print(f"Error de Ollama ({config.llm.host}, modelo {config.llm.modelo}): {e}", file=sys.stderr)
        return 1
    except ConnectionError as e:                     # Ollama caído o túnel cerrado
        print(f"No se puede conectar con Ollama en {config.llm.host}: {e}", file=sys.stderr)
        return 1
    except ResponseHandlingException as e:           # Qdrant caído
        print(f"No se puede conectar con Qdrant en {config.qdrant.url}: {e}", file=sys.stderr)
        return 1

    if not args.sin_log:
        guardar_registro(registro)

    if args.json:
        print(json.dumps(registro, ensure_ascii=False, indent=2))
    else:
        print(formatear_salida(registro["resultado"]))
        t = registro["tiempos"]
        print(f"\n[{t['total']:.2f} s en total · LLM {t.get('llm', 0):.2f} s · {config.llm.modelo}]",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())