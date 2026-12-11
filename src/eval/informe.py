"""
Métricas automáticas de la evaluación de respuestas (T9): abstención, citas y latencia.

Uso: python -m eval.informe --archivo respuestas_<modelo>_<idioma>.json
"""

import argparse
import json
import statistics
from typing import Any, Dict, List, Optional
from collections import Counter

from eval.recuperacion import acierta
from ingest.corpus import ruta_datos

def cargar_respuestas(archivo: str) -> List[Dict[str, Any]]:
    """
        Carga las respuestas de eval/respuestas.py.
    """

    ruta = ruta_datos("eval") / archivo
    with ruta.open(encoding="utf-8") as f:
        return json.load(f)["registros"]


def capa(r: Dict[str, Any]) -> Optional[str]:
    """
        Vemos quién frenó la respuesta.
        None si se respondió
        si no se respondió: umbral, json, sin_citas o llm.
    """
    if r["encontrada"]:
        return None
    avisos = r["avisos"]
    if "umbral" in avisos:
        return "umbral"       # el reranker no encontró nada relevante, ni se llamó al LLM
    if "json_invalido" in avisos:
        return "json"         # el LLM devolvió algo que no se pudo leer
    if "sin_citas" in avisos:
        return "sin_citas"    # respondió, pero sin citas válidas, y la validación la tiró
    return "llm"              # el propio LLM dijo NO_ENCONTRADO


def cita_correcta(r: Dict[str, Any]) -> bool:
    """
        Comprobamos si alguna cita del bot apunta a una página esperada. 
        Solo para reglamento y faq.
    """
    return any(acierta(c, r) for c in r["citas"])


def resumen_dentro(registros: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
        Resumen de los registros de eval/respuestas.py.
        Devuelve un diccionario con:
        - n: número de registros
        - respondidas: fracción de registros respondidos
        - abstencion_falsa: Counter de capas que frenaron la respuesta
        - cita_correcta: fracción de respondidas con cita correcta (solo preguntas con páginas esperadas)
        - util: fracción de registros con páginas esperadas que tienen cita correcta
        - precision_citas: fracción de citas correctas sobre todas las citas (solo preguntas con páginas esperadas)
    """
    respondidas = [r for r in registros if r["encontrada"]]
    con_paginas = [r for r in registros if r.get("paginas")]
    respondidas_con_paginas = [r for r in respondidas if r.get("paginas")]
    correctas = [r for r in respondidas_con_paginas if cita_correcta(r)]
    citas = [(c, r) for r in respondidas_con_paginas for c in r["citas"]]
    return {
        "n": len(registros),
        "respondidas": len(respondidas) / len(registros) if registros else 0.0,
        "abstencion_falsa": Counter(capa(r) for r in registros if not r["encontrada"]),
        "cita_correcta": len(correctas) / len(respondidas_con_paginas) if respondidas_con_paginas else 0.0,
        "util": len(correctas) / len(con_paginas) if con_paginas else 0.0,
        "precision_citas": sum(acierta(c, r) for c, r in citas) / len(citas) if citas else 0.0,
    }


def resumen_fuera(registros):
    """Abstención correcta por categoría de las preguntas fuera de dominio."""
    fuera = [r for r in registros if r["conjunto"] == "fuera"]
    salida = {}
    for cat in ("ajena", "otro_juego", "inexistente"):
        rs = [r for r in fuera if r["categoria"] == cat]
        salida[cat] = {"n": len(rs),
                       "abstencion": sum(not r["encontrada"] for r in rs) / len(rs) if rs else 0.0,
                       "capas": Counter(capa(r) for r in rs)}   # None = respondió (mal)
    return salida


def resumen_juez(registros: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Notas del juez LLM del conjunto de reglas del reglamento o faq."""
    juzgadas = [r for r in registros if "juicio" in r]
    notas = Counter(r["juicio"]["nota"] for r in juzgadas)
    n = len(juzgadas)
    return {
        "juzgadas": n,
        "correcta": notas[2] / n if n else 0.0,
        "parcial": notas[1] / n if n else 0.0,
        "incorrecta": notas[0] / n if n else 0.0,
        "media": sum(r["juicio"]["nota"] for r in juzgadas) / n if n else 0.0,
        "correctas_total": notas[2] / len(registros) if registros else 0.0,
    }


def _mediana(valores: List[float]) -> float:
    return statistics.median(valores) if valores else 0.0


def _p90(valores: List[float]) -> float:
    if not valores:
        return 0.0
    if len(valores) == 1:
        return valores[0]
    return statistics.quantiles(valores, n=10)[-1]


def latencia(registros: List[Dict[str, Any]]) -> Dict[str, float]:
    """
        Mediana y p90 de la latencia total y del LLM.
    """
    total = [r["tiempos"]["total"] for r in registros[1:]] or [r["tiempos"]["total"] for r in registros]
    llm = [r["tiempos"]["llm"] for r in registros if "llm" in r["tiempos"]]

    return {
        "total_mediana": _mediana(total),
        "total_p90": _p90(total),
        "llm_mediana": _mediana(llm),
        "llm_p90": _p90(llm),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archivo", required=True, help="archivo de eval/respuestas.py con las respuestas a evaluar")
    args = parser.parse_args()

    registros = cargar_respuestas(args.archivo)

    for conjunto in ("reglamento", "faq"):
        regs = [r for r in registros if r["conjunto"] == conjunto]
        s = resumen_dentro(regs)
        print(f"{conjunto:<11} n={s['n']}  respondidas {s['respondidas']:.1%}  "
            f"cita_correcta {s['cita_correcta']:.1%}  útil {s['util']:.1%}  "
            f"precisión {s['precision_citas']:.1%}  abstención falsa {dict(s['abstencion_falsa'])}")

        if any("juicio" in r for r in regs):
            j = resumen_juez(regs)
            print(f"{'':<11} juez: {j['juzgadas']} juzgadas  correcta {j['correcta']:.1%}  "
                f"parcial {j['parcial']:.1%}  incorrecta {j['incorrecta']:.1%}  "
                f"media {j['media']:.2f}  correctas/total {j['correctas_total']:.1%}")

    for cat, s in resumen_fuera(registros).items():
        print(f"{cat:<11} n={s['n']}  abstención {s['abstencion']:.1%}  {dict(s['capas'])}")

    lat = latencia(registros)
    print(f"latencia total: mediana {lat['total_mediana']:.2f}s  p90 {lat['total_p90']:.2f}s · "
      f"LLM: mediana {lat['llm_mediana']:.2f}s  p90 {lat['llm_p90']:.2f}s")


if __name__ == "__main__":
    main()