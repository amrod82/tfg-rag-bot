"""
Calibración del umbral de abstención (T11).

Para cada pregunta de dentro (reglamento, FAQ) y de fuera de dominio, en español y en inglés,
guarda la mejor puntuación del coseno y del reranker, y muestra qué fracción de cada grupo se
conserva (dentro) o se rechaza (fuera) con cada umbral candidato.

Uso: python -m eval.umbral [--desde-json]
"""
import argparse
import json
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from ingest.config import ruta_raiz
from ingest.corpus import corpus_activo, ruta_datos
from rag.recuperacion import cargar_modelo, codificar_pregunta, buscar, reordenar
from rag.traducir import traducir
from embeddings.qdrant import obtener_cliente
from embeddings.config import cargar_config_rag

IDIOMAS = {"es": "pregunta", "en": "pregunta_original"}

GRUPOS_DENTRO = ("reglamento", "faq")
GRUPOS_FUERA = ("ajena", "otro_juego", "inexistente")

DESTINO = "umbral.json"


def cargar_preguntas(archivo: str) -> List[Dict[str, Any]]:
    """
        Preguntas de eval/<archivo> sin importar 
        si tienen páginas esperadas o no.
    """

    ruta = ruta_raiz() / archivo
    with ruta.open(encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def grupo(r: Dict[str, Any]) -> str:
    """Columna de la tabla: 'reglamento', 'faq' o la categoría de fuera."""
    if r["conjunto"] == "fuera":
        return r["categoria"]
    return r["conjunto"]


def proporcion(regs, condicion) -> Optional[float]:
    """Fracción de registros que cumplen la condición; None si no hay registros."""
    total = len(regs)
    if total == 0:
        return None
    return sum(1 for r in regs if condicion(r)) / total


def tasas(registros, campo: str, umbral: float,
          idioma: Optional[str] = None) -> Dict[str, Optional[float]]:
    """Fracción conservada (dentro) o rechazada (fuera) con ese umbral."""
    if idioma:
        registros = [r for r in registros if r["idioma"] == idioma]

    def pasa(r):
        return r[campo] >= umbral

    def rechaza(r):
        return r[campo] < umbral

    resultado = {}
    for g in GRUPOS_DENTRO:
        resultado[g] = proporcion([r for r in registros if grupo(r) == g], pasa)
    for g in GRUPOS_FUERA:
        resultado[g] = proporcion([r for r in registros if grupo(r) == g], rechaza)
    resultado["dentro"] = proporcion([r for r in registros if r["conjunto"] != "fuera"], pasa)
    resultado["fuera"] = proporcion([r for r in registros if r["conjunto"] == "fuera"], rechaza)
    return resultado


UMBRALES = [0.001, 0.005, 0.01, 0.02, 0.03] + [i / 20 for i in range(1, 21)]
COLUMNAS = GRUPOS_DENTRO + GRUPOS_FUERA + ("dentro", "fuera")

def imprimir_tabla(registros, campo: str, idioma: Optional[str] = None) -> None:
    print(f"\n{campo} · idioma: {idioma or 'todos'}")
    print(f"{'umbral':>7}" + "".join(f"{c:>12}" for c in COLUMNAS))
    for u in UMBRALES:
        t = tasas(registros, campo, u, idioma)
        celdas = "".join(f"{'-':>12}" if t[c] is None else f"{t[c]:>12.1%}" for c in COLUMNAS)
        print(f"{u:>7.3f}" + celdas)


def puntuar(config) -> List[Dict[str, Any]]:
    """Un registro por pregunta e idioma con la mejor puntuación del coseno y del reranker."""
    modelo = cargar_modelo(config)
    qdrant = obtener_cliente()

    registros = []
    for conjunto, archivo in corpus_activo().preguntas.items():
        preguntas = cargar_preguntas(archivo)
        print(f"{conjunto}: {len(preguntas)} preguntas × {len(IDIOMAS)} idiomas", flush=True)

        for pregunta in preguntas:
            for idioma, campo in IDIOMAS.items():
                if campo not in pregunta:
                    continue
                texto = pregunta[campo]

                traducida = traducir(texto, idioma, config)      # igual que el bot (T13)
                consultas = [texto] if traducida == texto else [texto, traducida]

                candidatos, reordenados = [], []
                for consulta in consultas:
                    lista = buscar(codificar_pregunta(consulta, modelo, config), qdrant, config)
                    candidatos += lista
                    reordenados += reordenar(consulta, lista, config)

                mejor = max(reordenados, key=lambda f: f["score_rerank"])
                registros.append({
                    "id": pregunta["id"],
                    "conjunto": conjunto,
                    "categoria": pregunta.get("categoria"),
                    "solapa_tow": pregunta.get("solapa_tow", False),
                    "idioma": idioma,
                    "traducida": traducida,
                    "coseno_max": max(f["score"] for f in candidatos),
                    "rerank_max": mejor["score_rerank"],
                    "seccion_mejor": mejor["seccion_txt"],
                    "fragmento_mejor": mejor["id"],
                })
                if len(registros) % 100 == 0:
                    print(f"  {len(registros)} consultas", flush=True)
    return registros


def guardar(registros: List[Dict[str, Any]], config, segundos: float) -> None:
    """Guarda los registros junto con la configuración con la que se calcularon."""
    salida = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo": config.embeddings.modelo,
        "coleccion": config.qdrant.coleccion,
        "reranker": {"modelo": config.reranker.modelo, "candidatos": config.reranker.candidatos,
                     "dtype": config.reranker.dtype},
        "corpus": corpus_activo().clave,
        "conjuntos": corpus_activo().preguntas,
        "segundos": round(segundos, 1),
        "registros": registros,
    }
    
    destino = ruta_datos("eval", DESTINO)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Guardado en {destino}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibra el umbral de abstención.")
    parser.add_argument("--desde-json", action="store_true",
                        help=f"no recalcula: lee {DESTINO} y solo imprime las tablas")
    args = parser.parse_args()

    if args.desde_json:
        registros = json.loads(ruta_datos("eval", DESTINO).read_text(encoding="utf-8"))["registros"]
    else:
        config = cargar_config_rag()
        inicio = time.perf_counter()
        registros = puntuar(config)
        segundos = time.perf_counter() - inicio
        print(f"{len(registros)} registros en {segundos:.0f} s")
        guardar(registros, config, segundos)

    for campo in ("rerank_max", "coseno_max"):
        for idioma in (None, *IDIOMAS):
            imprimir_tabla(registros, campo, idioma)


if __name__ == "__main__":
    main()
