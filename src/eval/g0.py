"""G0: RAG genérico de referencia para medir cuánto aporta la adaptación al dominio.

Trocea cada PDF del corpus (salvo los FAQ) en trozos fijos de 500 tokens con 50 de
solape, sin cruzar páginas, los codifica con bge-m3 y busca por coseno (top 5). Mide
hit@1, hit@5 y MRR con las mismas preguntas y la misma función de acierto que el sistema
actual, que se evalúa en el mismo script.
"""
import json
import pymupdf
from tokenizers import Tokenizer
import numpy as np

from ingest.chunk import ChunkConfig
from ingest.corpus import ruta_datos
from ingest.config import cargar_config, pagina_excluida
from embeddings.config import cargar_config_rag
from embeddings.qdrant import obtener_cliente
from eval.recuperacion import FILTRO_SIN_FAQ, IDIOMAS, cargar_preguntas, conjuntos, rango_primer_acierto
from rag.recuperacion import buscar, cargar_modelo, codificar_pregunta, reordenar


TAM, SOLAPE, K = 500, 50, 5


def trocear_pdf(ruta, tokenizer, config):
    """Trozos fijos por página, con las mismas claves que los fragmentos del sistema."""
    primera, ultima = config["paginas_incluidas"]
    desfase = config.get("desfase_pagina_impresa", 0)
    trozos = []
    with pymupdf.open(ruta) as pdf:
        ultima = ultima or len(pdf)
        for i, pagina in enumerate(pdf, start=1):
            if not primera <= i <= ultima or pagina_excluida(i, config):
                continue
            
            ids = tokenizer.encode(pagina.get_text(), add_special_tokens=False).ids
            
            for inicio in range(0, max(len(ids), 1), TAM - SOLAPE):
                texto = tokenizer.decode(ids[inicio:inicio + TAM]).strip()
                if texto:
                    trozos.append({"documento": ruta.name, "pagina_inicio": i + desfase,
                                   "pagina_fin": i + desfase, "texto": texto})
                if inicio + TAM >= len(ids):
                    break
    return trozos


def construir_indice(modelo, tokenizer):
    """Todos los trozos del juego y la matriz con sus vectores."""
    trozos = []
    for ruta in sorted(ruta_datos("pdf").glob("*.pdf")):
        config = cargar_config(ruta)
        if config["tipo_documento"] == "faq":
            continue

        trozos += trocear_pdf(ruta, tokenizer, config)

    vectores = modelo.encode([t["texto"] for t in trozos], batch_size=32,
                             normalize_embeddings=True, show_progress_bar=True)
    return trozos, vectores


def buscar_g0(pregunta, indice, modelo):
    """Los K trozos cuyo vector se parece más al de la pregunta."""
    trozos, vectores = indice
    q = modelo.encode([pregunta], normalize_embeddings=True, show_progress_bar=False)[0]
    parecido = vectores @ q                   
    mejores = np.argsort(-parecido)[:K]       

    return [trozos[i] for i in mejores]


def buscar_sistema(pregunta, modelo, qdrant, config):
    """Los K fragmentos que el bot le pasaría al LLM, sin contar los FAQ."""
    vector = codificar_pregunta(pregunta, modelo, config)
    candidatos = buscar(vector, qdrant, config, FILTRO_SIN_FAQ)
    if config.reranker.activo:
        candidatos = reordenar(pregunta, candidatos, config)

    return candidatos[:K]


def evaluar(preguntas, campo, buscador):
    """Hace todas las preguntas a un buscador y resume en qué puesto acierta."""
    rangos = {}
    for p in preguntas:
        resultados = buscador(p[campo])
        rangos[p["id"]] = rango_primer_acierto(resultados, p)   # 1 a 5, o None si no aparece
    n = len(rangos)
    return {"n": n,
            "hit@1": sum(r == 1 for r in rangos.values()) / n,
            "hit@5": sum(r is not None for r in rangos.values()) / n,
            "mrr": sum(1 / r for r in rangos.values() if r) / n,
            "rangos": rangos}


def main() -> None:
    config = cargar_config_rag()
    modelo = cargar_modelo(config)
    qdrant = obtener_cliente()
    tokenizer = Tokenizer.from_pretrained(ChunkConfig().modelo_tokens)
    indice = construir_indice(modelo, tokenizer)

    def con_g0(pregunta):
        return buscar_g0(pregunta, indice, modelo)

    def con_sistema(pregunta):
        return buscar_sistema(pregunta, modelo, qdrant, config)

    resultados = {}
    for conjunto, archivo in conjuntos().items():
        for idioma, campo in IDIOMAS.items():
            # Mansiones solo tiene preguntas en español: sin texto en ese idioma, se salta
            preguntas = [p for p in cargar_preguntas(archivo) if campo in p]
            if not preguntas:
                continue
            for nombre, buscador in {"g0": con_g0, "sistema": con_sistema}.items():
                clave = f"{conjunto}/{idioma}/{nombre}"
                r = evaluar(preguntas, campo, buscador)
                resultados[clave] = r
                print(f"{clave:<24}{r['n']:>4}{r['hit@1']:>8.1%}{r['hit@5']:>8.1%}{r['mrr']:>8.3f}")

    destino = ruta_datos("eval", "g0.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Guardado en", destino)


if __name__ == "__main__":
    main()
