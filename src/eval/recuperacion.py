"""
Evaluación de la recuperación: ¿está la página de la regla entre los K primeros fragmentos?

Uso: python -m eval.recuperacion [--conjunto faq|reglamento|todos]

Conjuntos (en eval/):
- faq: questions_v1.jsonl. Preguntas del FAQ; el objetivo es la página de la regla
  relacionada en el reglamento o libro de ejército. Páginas en numeración del PDF.
- reglamento: questions_reglamento_v1.jsonl. Preguntas escritas a partir del reglamento,
  ajenas al FAQ (conjunto de control). Páginas en numeración impresa.

En los dos se excluyen los FAQ del índice, para que la pregunta no encuentre su propia
entrada (fuga). Cada pregunta se evalúa en inglés (pregunta_original) y en español
(pregunta). El resultado se guarda en la carpeta eval/ de los datos del corpus.
"""
import argparse
import json
from datetime import datetime
from functools import cache
from typing import Any, Dict, List, Optional

from qdrant_client import models

from embeddings.config import cargar_config_rag, RagConfig
from ingest.config import cargar_config, ruta_raiz
from rag.recuperacion import a_fragmentos, reordenar
from ingest.corpus import corpus_activo, ruta_datos

K = 10
CORTES = (1, 3, 5, 10)

# Campo de cada pregunta que se usa como consulta en cada idioma.
IDIOMAS: Dict[str, str] = {"en": "pregunta_original", "es": "pregunta"}


# Todo menos los FAQ, sea cual sea el juego: el reglamento, los libros de ejército, etc.
FILTRO_SIN_FAQ = models.Filter(
    must_not=[models.FieldCondition(key="tipo_documento", match=models.MatchValue(value="faq"))]
)

DESTINO = "recuperacion_reglas.json"

@cache
def desfase(documento: str) -> int:
    """Desfase PDF -> página impresa del documento, el mismo que aplicó la ingesta."""
    return cargar_config(documento).get("desfase_pagina_impresa", 0)


def documento_de(libro: str) -> str:
    """PDF donde están las páginas esperadas de las preguntas de ese libro (según el corpus activo)."""
    return corpus_activo().libros[libro]


def cargar_preguntas(archivo: str) -> List[Dict[str, Any]]:
    """Preguntas de eval/<archivo> que tienen páginas esperadas."""
    ruta = ruta_raiz() / archivo
    with ruta.open(encoding="utf-8") as f:
        preguntas = [json.loads(linea) for linea in f if linea.strip()]
    evaluables = [p for p in preguntas if p.get("paginas")]
    print(f"{archivo}: {len(preguntas)} preguntas, {len(evaluables)} evaluables")
    return evaluables


def comprobar_libros(preguntas: List[Dict[str, Any]]) -> None:
    """Falla si alguna pregunta tiene un libro sin documento asignado en corpus_activo().libros.keys()."""
    desconocidos = {p["libro"] for p in preguntas} - set(corpus_activo().libros.keys())
    if desconocidos:
        raise ValueError(f"Libros sin documento en corpus_activo().libros: {sorted(desconocidos)}")


def paginas_esperadas(pregunta: Dict[str, Any]) -> List[int]:
    """
    Páginas esperadas en la numeración del payload (impresa).

    Las preguntas indican su numeración con "numeracion": "impresa" o "pdf". Si no lo
    indican, se asume "pdf" (es la de questions_v1) y se suma el desfase del documento.
    """
    if pregunta.get("numeracion", "pdf") == "impresa":
        return list(pregunta["paginas"])
    d = desfase(documento_de(pregunta["libro"]))
    return [p + d for p in pregunta["paginas"]]


def acierta(payload: Dict[str, Any], pregunta: Dict[str, Any]) -> bool:
    """True si el fragmento es del documento esperado y cubre alguna de las páginas esperadas."""
    if payload["documento"] != documento_de(pregunta["libro"]):
        return False
    return any(payload["pagina_inicio"] <= p <= payload["pagina_fin"]
               for p in paginas_esperadas(pregunta))


def rango_primer_acierto(frags: List[Dict[str, Any]], pregunta: Dict[str, Any]) -> Optional[int]:
    """Posición (desde 1) del primer fragmento que acierta, o None si ninguno de los K acierta."""
    for i, frag in enumerate(frags, start=1):
        if acierta(frag, pregunta):
            return i
    return None


def metricas(rangos: List[Optional[int]]) -> Dict[str, float]:
    """hit@k para cada corte y MRR@K a partir de los rangos de todas las preguntas."""
    n = len(rangos)
    if n == 0:
        return {}
    resultado = {
        f"hit@{k}": sum(1 for r in rangos if r is not None and r <= k) / n
        for k in CORTES
    }
    resultado[f"MRR@{K}"] = sum(1 / r for r in rangos if r is not None) / n
    return resultado


def distancia_paginas(payload: Dict[str, Any], esperadas: List[int]) -> int:
    """Páginas que separan el fragmento de la página esperada más cercana (0 si la cubre)."""
    ini, fin = payload["pagina_inicio"], payload["pagina_fin"]
    return min(0 if ini <= p <= fin else min(abs(p - ini), abs(p - fin)) for p in esperadas)


def imprimir_fallo(etiqueta: str, pregunta: Dict[str, Any], frags: List[Dict[str, Any]]) -> None:
    """Muestra una pregunta fallida y los K fragmentos recuperados, para ver por qué falla."""
    esperadas = paginas_esperadas(pregunta)
    documento = documento_de(pregunta["libro"])
    print(f"\n{etiqueta}  {pregunta['id']}  esperadas={pregunta['paginas']} "
          f"({pregunta.get('numeracion', 'pdf')})  en_payload={esperadas}  [{documento}]")
    campo = IDIOMAS.get(etiqueta.rsplit("/", 1)[-1], "pregunta_original")
    print(f"  P: {pregunta[campo][:120]}")
    
    for i, frag in enumerate(frags, start=1):
        mismo_doc = frag["documento"] == documento
        marca = f"+{distancia_paginas(frag, esperadas)}" if mismo_doc else "≠"
        score = frag.get("score_rrf", frag.get("score_rerank", frag["score"]))
        print(f"  {i:>2}. {score:.3f}  {marca:>4}  {frag['documento'][:28]:<28}  "
              f"p.{frag['pagina_inicio']}-{frag['pagina_fin']}  {(frag.get('seccion_txt') or '')[:60]}")


def evaluar(qdrant, coleccion: str, vectores, preguntas: List[Dict[str, Any]], etiqueta: str,
            consultas: Optional[List[str]] = None, rerank: bool = False,
            config: Optional[RagConfig] = None) -> Dict[str, Any]:
    """Consulta Qdrant con cada vector (y reordena si rerank) y devuelve métricas, fallos y rangos."""
    rangos: List[Optional[int]] = []
    fallos: List[str] = []
    tops: Dict[str, List[str]] = {}
    
    consultas = consultas or [None] * len(preguntas)
    limite = config.reranker.candidatos if rerank else K

    for vector, consulta, pregunta in zip(vectores, consultas, preguntas):
        res = qdrant.query_points(
            coleccion,
            query=vector.tolist(),
            query_filter=FILTRO_SIN_FAQ,
            limit=limite,
            with_payload=["documento", "pagina_inicio", "pagina_fin", "seccion_txt", "texto"],
        )
        frags = a_fragmentos(res.points)
        if rerank:
            frags = reordenar(consulta, frags, config)
        frags = frags[:K]

        tops[pregunta["id"]] = [
            f"p.{f['pagina_inicio']}-{f['pagina_fin']} {f.get('seccion_txt') or ''}"
            for f in frags[:3]
        ]

        rango = rango_primer_acierto(frags, pregunta)
        rangos.append(rango)
        if rango is None:
            fallos.append(pregunta["id"])
            imprimir_fallo(etiqueta, pregunta, frags)

    return {
        "n": len(preguntas),
        "metricas": metricas(rangos),
        "fallos": fallos,
        "rangos": {p["id"]: r for p, r in zip(preguntas, rangos)},
        "top3": tops,
    }


def conjuntos() -> Dict[str, str]:
    """Conjuntos con páginas esperadas (faq y reglamento) que tenga el corpus activo."""
    return {k: v for k, v in corpus_activo().preguntas.items() if k in ("faq", "reglamento")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa la recuperación por conjunto e idioma.")
    parser.add_argument("--conjunto", choices=[*conjuntos(), "todos"], default="todos")
    parser.add_argument("--rerank", action="store_true", help="Reordena con el reranker de rag.yaml")
    parser.add_argument("--salida", help="nombre del JSON en data/eval/ (por defecto, el automático)")
    args = parser.parse_args()
    nombres = list(conjuntos()) if args.conjunto == "todos" else [args.conjunto]

    # Importaciones pesadas aquí, para que los tests de las funciones no carguen torch ni Qdrant.
    import torch
    from sentence_transformers import SentenceTransformer
    from embeddings.qdrant import obtener_cliente

    config = cargar_config_rag()
    modelo = SentenceTransformer(
        config.embeddings.modelo,
        device=config.embeddings.dispositivo,
        model_kwargs={
            "torch_dtype": getattr(torch, config.embeddings.dtype),
            "attn_implementation": config.embeddings.attn_implementation,
        },
    )

    def codificar(textos: List[str]):
        return modelo.encode(
            textos,
            batch_size=config.embeddings.batch_size,
            normalize_embeddings=config.embeddings.normalizar,
            show_progress_bar=False,
        )

    qdrant = obtener_cliente()
    resultados: Dict[str, Dict[str, Any]] = {}

    for nombre in nombres:
        preguntas = cargar_preguntas(conjuntos()[nombre])
        comprobar_libros(preguntas)
        resultados[nombre] = {}
        for idioma, campo in IDIOMAS.items():
            preguntas_idioma = [p for p in preguntas if campo in p]
            if not preguntas_idioma:
                continue
            consultas = [p[campo] for p in preguntas_idioma]
            resultados[nombre][idioma] = evaluar(
                qdrant, config.qdrant.coleccion, codificar(consultas), preguntas_idioma,
                f"{nombre}/{idioma}", consultas, args.rerank, config,
            )

    if args.salida:
        nombre = args.salida
    elif args.rerank:
        sufijo = "_rerank" if config.reranker.fusion == "ninguna" else f"_rerank_{config.reranker.fusion}"
        nombre = DESTINO.replace(".json", f"{sufijo}.json")
    else:
        nombre = DESTINO
    destino = ruta_datos("eval", nombre)
    
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "k": K,
        "modelo": config.embeddings.modelo,
        "rerank": ({"modelo": config.reranker.modelo,
                    "candidatos": config.reranker.candidatos,
                    "fusion": config.reranker.fusion,
                    "rrf_k": config.reranker.rrf_k}
                   if args.rerank else None),
        "coleccion": config.qdrant.coleccion,
        "corpus": corpus_activo().clave,
        "desfases": {doc: desfase(doc) for doc in corpus_activo().libros.values()},
        "resultados": resultados,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    
    print(f"Guardado en {destino}")


if __name__ == "__main__":
    main()
