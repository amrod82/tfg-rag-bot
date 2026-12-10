"""
Validación manual del juez LLM (T9).

Exporta una muestra estratificada de respuestas ya juzgadas a un CSV para puntuarlas a mano,
SIN la nota ni el motivo del juez (para no anclar al evaluador humano).

Uso:
    python -m eval.validacion exportar --archivo respuestas_<modelo>_<idioma>.json [--n 20]
    python -m eval.validacion comparar --archivo respuestas_<modelo>_<idioma>.json

Después se abre data/eval/validacion_manual.csv con LibreOffice o Excel y se rellena la columna
nota_humana con el mismo criterio que el juez:
    2 = misma conclusión que la referencia y sin contradecirla (más detalle correcto no resta)
    1 = conclusión correcta pero omite una condición o excepción importante, o tiene un error menor
    0 = conclusión distinta, o inventa datos que contradicen la referencia
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from eval.informe import cargar_respuestas
from ingest.corpus import ruta_datos

DESTINO = "validacion_manual.csv"
CONJUNTOS = ("reglamento", "faq")
COLUMNAS = ("id", "conjunto", "pregunta", "respuesta_ref", "respuesta", "nota_humana")
SEMILLA = 42


def muestra(registros: List[Dict[str, Any]], n: int, semilla: int = SEMILLA) -> List[Dict[str, Any]]:
    """
    n respuestas juzgadas, repartidas a partes iguales entre reglamento y FAQ (reproducible).
    Se ordenan por id dentro de cada conjunto antes de muestrear, para no depender del orden del JSON.
    """
    por_conjunto = n // len(CONJUNTOS)
    rng = random.Random(semilla)
    elegidas = []
    for conjunto in CONJUNTOS:
        juzgadas = sorted((r for r in registros if r["conjunto"] == conjunto and "juicio" in r),
                          key=lambda r: r["id"])
        if len(juzgadas) < por_conjunto:
            raise ValueError(f"{conjunto}: solo hay {len(juzgadas)} respuestas juzgadas, se piden {por_conjunto}")
        elegidas += rng.sample(juzgadas, por_conjunto)
    return elegidas


def fila(r: Dict[str, Any]) -> Dict[str, Any]:
    """Fila del CSV: lo necesario para puntuar, sin la nota ni el motivo del juez."""
    return {"id": r["id"], "conjunto": r["conjunto"], "pregunta": r["pregunta"],
            "respuesta_ref": r["respuesta_ref"], "respuesta": r["respuesta"], "nota_humana": ""}


def exportar(archivo: str, n: int) -> Path:
    destino = ruta_datos("eval", DESTINO)
    if destino.exists():
        # Nunca se sobrescribe: contendría las notas manuales.
        raise FileExistsError(f"{destino} ya existe; bórralo o renómbralo si quieres generar otra muestra")

    filas = [fila(r) for r in muestra(cargar_respuestas(archivo), n)]
    destino.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel reconoce la codificación y muestra bien los acentos.
    with destino.open("w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)
    return destino


NOTAS = (0, 1, 2)


def pares(registros: List[Dict[str, Any]], filas: List[Dict[str, str]]) -> List[Tuple[int, int]]:
    """(nota humana, nota del juez) de cada fila puntuada del CSV."""
    juez = {(r["conjunto"], r["id"]): r["juicio"]["nota"] for r in registros if "juicio" in r}
    resultado = []
    for f in filas:
        if not f["nota_humana"].strip():
            raise ValueError(f"{f['id']}: falta nota_humana")
        resultado.append((int(f["nota_humana"]), juez[(f["conjunto"], f["id"])]))
    return resultado


def acuerdo(pares_: List[Tuple[int, int]]) -> float:
    """Fracción de respuestas en las que humano y juez dan la misma nota."""
    return sum(h == j for h, j in pares_) / len(pares_)


def kappa(pares_: List[Tuple[int, int]]) -> float:
    """
    Kappa de Cohen: acuerdo corregido por el que se daría por azar.
        κ = (p_o - p_e) / (1 - p_e)
    p_o = acuerdo observado; p_e = Σ_k P(humano = k) · P(juez = k).
    1 = acuerdo perfecto, 0 = el esperable por azar. Orientativo: > 0,6 sustancial, > 0,8 casi perfecto.
    """
    n = len(pares_)
    p_o = acuerdo(pares_)
    p_e = sum((sum(h == k for h, _ in pares_) / n) * (sum(j == k for _, j in pares_) / n) for k in NOTAS)
    return 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)


def confusion(pares_: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
    """Cuántas veces el humano dio la nota h y el juez la j."""
    return Counter(pares_)


def comparar(archivo: str) -> None:
    with (ruta_datos("eval", DESTINO)).open(encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    registros = cargar_respuestas(archivo)
    p = pares(registros, filas)

    print(f"{len(p)} respuestas · acuerdo exacto {acuerdo(p):.1%} · kappa de Cohen {kappa(p):.2f}")
    print(f"acuerdo en 'correcta o no' (2 frente a 0-1): {sum((h == 2) == (j == 2) for h, j in p) / len(p):.1%}")
    m = confusion(p)
    print("\nfilas = humano, columnas = juez")
    print("       " + "".join(f"juez {k:<3}" for k in NOTAS))
    for h in NOTAS:
        print(f"hum {h}  " + "".join(f"{m[(h, j)]:>7} " for j in NOTAS))

    juicios = {(r["conjunto"], r["id"]): r["juicio"] for r in registros if "juicio" in r}
    discrepancias = [(f, juicios[(f["conjunto"], f["id"])]) for f in filas
                     if int(f["nota_humana"]) != juicios[(f["conjunto"], f["id"])]["nota"]]
    if discrepancias:
        print("\nDiscrepancias:")
        for f, j in discrepancias:
            print(f"  {f['id']}: humano {f['nota_humana']} · juez {j['nota']} · {j['motivo']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validación manual del juez LLM.")
    ordenes = parser.add_subparsers(dest="orden", required=True)
    exp = ordenes.add_parser("exportar", help=f"crea {DESTINO} con la muestra a puntuar")
    exp.add_argument("--archivo", required=True, help="respuestas_<modelo>_<idioma>.json en data/eval/")
    exp.add_argument("--n", type=int, default=20, help="tamaño de la muestra, mitad reglamento y mitad FAQ")
    com = ordenes.add_parser("comparar", help="acuerdo entre las notas manuales y las del juez")
    com.add_argument("--archivo", required=True, help="el mismo JSON juzgado del que se exportó la muestra")
    args = parser.parse_args()

    if args.orden == "exportar":
        destino = exportar(args.archivo, args.n)
        print(f"Muestra de {args.n} respuestas en {destino}. Rellena la columna nota_humana con 0, 1 o 2.")
    else:
        comparar(args.archivo)


if __name__ == "__main__":
    main()
