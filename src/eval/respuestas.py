import argparse
import json
from typing import Any, Dict

from embeddings.config import cargar_config_rag, RagConfig
from eval.umbral import cargar_preguntas
from eval.recuperacion import IDIOMAS, FILTRO_SIN_FAQ
from rag.servicio import responder
from rag.cli import aplicar_argumentos
from ingest.corpus import corpus_activo, ruta_datos


def seleccionar_preguntas() -> list[tuple[str, dict]]:
    pares = []
    for conjunto, archivo in corpus_activo().preguntas.items():
        preguntas = cargar_preguntas(archivo)
        if conjunto == "faq":
            preguntas = [p for p in preguntas if p.get("revisado")]
        pares.extend((conjunto, p) for p in preguntas)
    return pares


def evaluar(conjunto: str, pregunta: dict, config: RagConfig, idioma: str = "es", incluir_faq: bool = False) -> Dict[str, Any]:
    """Responde una pregunta de evaluación y devuelve lo necesario para medirla."""
    texto = pregunta[IDIOMAS[idioma]]

    filtro = FILTRO_SIN_FAQ if conjunto == "faq" and not incluir_faq else None
    registro = responder(texto, config, idioma, filtro)
    
    resultado = registro["resultado"]
    return {
        "id": pregunta["id"], 
        "conjunto": conjunto, 
        "categoria": pregunta.get("categoria"),
        "idioma": idioma, 
        "pregunta": texto, 
        "paginas": pregunta.get("paginas", []),
        "respuesta_ref": pregunta.get("respuesta_ref" if idioma == "es" else "respuesta_original"),
        "respuesta": resultado["respuesta"], 
        "encontrada": resultado["encontrada"],
        "citas": resultado["citas"], 
        "avisos": resultado["avisos"], 
        "tiempos": registro["tiempos"],
        "libro": pregunta.get("libro"),
        "numeracion": pregunta.get("numeracion"),
        "solapa_tow": pregunta.get("solapa_tow", False),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--idioma", choices=list(IDIOMAS), default="es")
    parser.add_argument("--modelo", help="sustituye llm.modelo de rag.yaml (para T12)")
    parser.add_argument("--limite", type=int, help="evalúa solo las N primeras (pruebas)")
    parser.add_argument("--incluir-faq", action="store_true", help="no quita el FAQ del índice (escenario realista)")
    args = parser.parse_args()

    config = aplicar_argumentos(cargar_config_rag(), args.modelo, None)
    print(f"Evaluando {config.llm.modelo} en {args.idioma} con umbral {config.recuperacion.umbral}")

    campo = IDIOMAS[args.idioma]
    preguntas_seleccionadas = [
        (conjunto, p) for conjunto, p in seleccionar_preguntas() if campo in p
    ][:args.limite]   # [:None] = todas

    evaluaciones = []

    for i, (conjunto, pregunta) in enumerate(preguntas_seleccionadas, start=1):
        r = evaluar(conjunto, pregunta, config, args.idioma, args.incluir_faq)
        evaluaciones.append(r)
        print(f"[{i}/{len(preguntas_seleccionadas)}] {conjunto} {r['id']} encontrada={r['encontrada']} {r['tiempos']['total']:.1f}s", flush=True)

    nombre = config.llm.modelo.replace(":", "_").replace("/", "_")
    sufijo = "_con_faq" if args.incluir_faq else ""
    destino = ruta_datos("eval") / f"respuestas_{nombre}_{args.idioma}{sufijo}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({
            "modelo": config.llm.modelo, 
            "idioma": args.idioma,
            "umbral": config.recuperacion.umbral,
            "incluir_faq": args.incluir_faq,
            "registros": evaluaciones,
        }, 
        ensure_ascii=False, indent=2), encoding="utf-8")                                
    
    print(f"Guardado en {destino}")


if __name__ == "__main__":
    main()