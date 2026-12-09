"""
Interfaz de línea de comandos del asistente.

Uso: python -m rag.cli "pregunta" [--idioma en] [--modelo M] [--top-k N] [--json] [--sin-log]
"""
import argparse
import json
import sys
from dataclasses import replace
from typing import List, Optional

from embeddings.config import RagConfig, cargar_config_rag
from ingest.corpus import corpus_activo
from rag.formato import formatear_salida
from rag.servicio import guardar_registro, responder


def aplicar_argumentos(config: RagConfig, modelo: Optional[str], top_k: Optional[int]) -> RagConfig:
    """Config con el modelo y el top_k de la línea de comandos (la original no se toca: es frozen)."""
    if modelo:
        config = replace(config, llm=replace(config.llm, modelo=modelo))
    if top_k:
        config = replace(config, recuperacion=replace(config.recuperacion, top_k=top_k))
    return config


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"Pregunta al asistente de reglas de {corpus_activo().nombre}.")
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