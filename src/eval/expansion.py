"""T13: ¿mejora la recuperación en español si se añaden los términos del glosario en inglés?"""
import json

from embeddings.config import cargar_config_rag
from embeddings.qdrant import obtener_cliente
from eval.g0 import buscar_sistema, evaluar
from eval.recuperacion import cargar_preguntas, conjuntos
from ingest.corpus import ruta_datos
from rag.glosario import ampliar_consulta, cargar_glosario
from rag.recuperacion import cargar_modelo
from rag.traducir import traducir


def main() -> None:
    config = cargar_config_rag()
    modelo = cargar_modelo(config)
    qdrant = obtener_cliente()
    pares = cargar_glosario(ruta_datos("glosario", "glosario.yaml"))

    def base(pregunta):
        return buscar_sistema(pregunta, modelo, qdrant, config)

    def con_glosario(pregunta):
        return buscar_sistema(ampliar_consulta(pregunta, pares), modelo, qdrant, config)

    def traducida(pregunta):
        return buscar_sistema(traducir(pregunta, "es", config), modelo, qdrant, config)

    variantes = [("es_base", "pregunta", base),
                 ("es_glosario", "pregunta", con_glosario),
                 ("en_base", "pregunta_original", base),
                 ("es_traducida", "pregunta", traducida),]

    resultados = {}
    for conjunto, archivo in conjuntos().items():
        preguntas = cargar_preguntas(archivo)
        ampliadas = sum(ampliar_consulta(p["pregunta"], pares) != p["pregunta"] for p in preguntas)
        print(f"{conjunto}: se amplían {ampliadas} de {len(preguntas)} preguntas")
        for nombre, campo, buscador in variantes:
            validas = [p for p in preguntas if campo in p]
            r = evaluar(validas, campo, buscador)
            resultados[f"{conjunto}/{nombre}"] = r
            print(f"  {nombre:<12}{r['n']:>4}{r['hit@1']:>8.1%}{r['hit@5']:>8.1%}{r['mrr']:>8.3f}")

    destino = ruta_datos("eval", "expansion.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Guardado en", destino)


if __name__ == "__main__":
    main()