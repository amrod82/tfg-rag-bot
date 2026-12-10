import json
import argparse
from pathlib import Path
from typing import Any, Dict
from dataclasses import replace

from ollama import Client
from pydantic import BaseModel
from pydantic.fields import Field

from embeddings.config import RagConfig, cargar_config_rag
from ingest.corpus import corpus_activo, ruta_datos

class Juicio(BaseModel):
    motivo: str = Field(description="Una o dos frases justificando la nota.")
    nota: int = Field(ge=0, le=2, description="2 correcta, 1 parcial, 0 incorrecta.")


SISTEMA_JUEZ = """Eres un evaluador experto en las reglas de {nombre} encargado de calificar respuestas de un asistente comparándolas estrictamente con una respuesta de referencia.

REGLAS DE EVALUACIÓN:
1. Fuente única de verdad: Evalúa ÚNICAMENTE comparando la respuesta del asistente contra la respuesta de referencia proporcionada. Ignora por completo tu conocimiento previo del juego, incluso si crees que la referencia está incompleta o equivocada.
2. Criterio de extensión: Que la respuesta sea más larga, detallada o añada contexto adicional correcto NO resta puntos, siempre que no contradiga a la referencia.
3. Referencias cortas ("Sí." / "No."): Si la referencia es simplemente una afirmación o negación breve, otorga la máxima nota si la conclusión del candidato coincide y su explicación no la contradice.

ESCALA DE PUNTUACIÓN:
- 2 (Correcta): La respuesta coincide en conclusión y contenido clave con la referencia, sin contradicciones.
- 1 (Parcial): La respuesta acierta parte de la referencia pero omite un matiz/condición relevante, es ambigua o mezcla partes correctas con errores menores que no invierten la conclusión principal.
- 0 (Incorrecta): La respuesta contradice la referencia, llega a la conclusión opuesta, inventa reglas incompatibles con la referencia o no responde a la pregunta.

FORMATO DE SALIDA:
Devuelve ÚNICAMENTE un objeto JSON válido, sin bloques de código markdown, sin texto introductorio ni explicaciones fuera del JSON, siguiendo exactamente esta estructura y orden de claves:
{{
  "motivo": "Una o dos frases breves justificando la nota.",
  "nota": 2
}}"""


def cargar(archivo: str) -> Dict[str, Any]:
    """Cargar un JSON de eval/respuestas.py y devolverlo como diccionario."""
    ruta = ruta_datos("eval") / archivo
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def guardar(datos: Dict[str, Any], archivo: str) -> Path:
    """Reescribe data/eval/<archivo> con los juicios añadidos."""
    ruta = ruta_datos("eval") / archivo
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    
    return ruta


def juzgar(r: Dict[str, Any], cliente: Client, config: RagConfig) -> dict:
    usuario = (f"Pregunta: {r['pregunta']}\n\n"
               f"Respuesta de referencia: {r['respuesta_ref']}\n\n"
               f"Respuesta del asistente: {r['respuesta']}")
    resp = cliente.chat(config.juez.modelo,
        messages=[{"role": "system", "content": SISTEMA_JUEZ.format(nombre=corpus_activo().nombre)},
                  {"role": "user", "content": usuario}],
        format=Juicio.model_json_schema(),
        options={"temperature": 0, "seed": 42})
    j = Juicio.model_validate_json(resp.message.content)
    return {"nota": j.nota, "motivo": j.motivo, "modelo": config.juez.modelo}


def main()->None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archivo", required=True)
    parser.add_argument("--modelo", required=False, help="sustituye juez.modelo de rag.yaml")
    args = parser.parse_args()
    
    config = cargar_config_rag()
    if args.modelo:
        config = replace(config, juez=replace(config.juez, modelo=args.modelo))

    cliente = Client(host=config.juez.host)

    registros = cargar(args.archivo)

    pendientes = [r for r in registros["registros"]
        if r["conjunto"] != "fuera" and r["encontrada"] and "juicio" not in r]
    print(f"Juez {config.juez.modelo}: {len(pendientes)} respuestas pendientes")

    registros["juez"] = config.juez.modelo
    for i, r in enumerate(pendientes, start=1):
        r["juicio"] = juzgar(r, cliente, config)
        print(f"[{i}/{len(pendientes)}] {r['id']} nota={r['juicio']['nota']}", flush=True)

        if i % 10 == 0:
            ruta = guardar(registros, args.archivo)
            print(f"Guardado en {ruta}", flush=True)

    ruta = guardar(registros, args.archivo)
    print(f"Guardado en {ruta}")


if __name__ == "__main__":
    main()