"""
Verificación de la extracción contra el propio PDF (T6, paso 3).

Para cada PDF con su JSONL en data/bloques hace dos comprobaciones y escribe un
informe en data/verificacion/<pdf>/informe.md:

1. Palabras. Por cada página compara las palabras del JSONL con las que devuelve
   PyMuPDF en crudo (get_text("words")), sin bloques, tablas ni orden de lectura.
   Antes se quitan de la referencia las descartadas a propósito (texto oculto bajo
   el fondo, texto girado). Las que faltan son pérdidas y las que sobran, duplicados.
   No comprueba el orden: solo que no falte ni sobre texto.

2. Marcadores. Cada marcador del PDF debe aparecer como encabezado en su página.

No vuelve a extraer: lee el JSONL que haya, así que ejecuta antes ingest.extract.
"""
import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from ingest.config import cargar_config, ruta_raiz, pagina_excluida
from ingest.utils import configurar_logging
from ingest.corpus import ruta_datos

configurar_logging()
logger = logging.getLogger(__name__)

# Palabras de ejemplo que se listan por página en el informe.
MAX_EJEMPLOS = 40


def palabras(texto: str) -> List[str]:
    """
    Palabras de un texto, en minúsculas y sin puntuación.

    Cortar por todo lo que no sea letra o número hace comparables las dos
    extracciones: desaparecen las viñetas, los " | " de las tablas y los guiones,
    de modo que "sub-" + "phase" y "sub-phase" dan las mismas palabras.
    """
    return re.findall(r"\w+", unicodedata.normalize("NFKC", texto).lower())


def reconciliar_partidas(faltan: Counter, sobran: Counter) -> None:
    """
    Empareja las palabras que una extracción trae enteras y la otra en dos trozos.

    Son diferencias de troceado, no de contenido, y se dan en los dos sentidos:

    - Capitulares: el PDF trae "T" y "he" y el JSONL "The".
    - Palabras muy juntas: PyMuPDF devuelve "ToHit" y el JSONL "To Hit".

    Modifica los dos contadores, quitando la palabra entera de uno y sus trozos del otro.
    """
    for enteras, trozos in ((sobran, faltan), (faltan, sobran)):
        for palabra in list(enteras):
            for corte in range(1, len(palabra)):
                a, b = palabra[:corte], palabra[corte:]
                disponibles = trozos[a] // 2 if a == b else min(trozos[a], trozos[b])
                n = min(enteras[palabra], disponibles)
                if n > 0:
                    enteras[palabra] -= n
                    trozos[a] -= n
                    trozos[b] -= n

    # Quitar las entradas que se han quedado a cero.
    for contador in (faltan, sobran):
        for clave in [c for c, n in contador.items() if n <= 0]:
            del contador[clave]


def comparar_pagina(
    referencia: List[str],
    extraidas: List[str],
    ocultas: List[str],
    giradas: List[str],
) -> Dict[str, Any]:
    """
    Compara las palabras de una página del PDF con las del JSONL.

    Args:
        referencia (List[str]): Palabras de la página según PyMuPDF, en crudo.
        extraidas (List[str]): Palabras de los registros de la página.
        ocultas (List[str]): Palabras del texto oculto bajo la imagen de fondo.
        giradas (List[str]): Palabras de las líneas no horizontales.

    Returns:
        Dict[str, Any]: Recuentos y los contadores "perdidas" y "sobrantes".
    """
    # Lo descartado a propósito se quita de la referencia antes de comparar. Así,
    # si el extractor lo incluyera por error, aparecería como sobrante.
    esperadas = Counter(referencia)
    por_ocultas = esperadas & Counter(ocultas)
    esperadas -= por_ocultas
    por_giradas = esperadas & Counter(giradas)
    esperadas -= por_giradas

    faltan = esperadas - Counter(extraidas)
    sobran = Counter(extraidas) - esperadas
    reconciliar_partidas(faltan, sobran)

    return {
        "referencia": len(referencia),
        "ocultas": sum(por_ocultas.values()),
        "giradas": sum(por_giradas.values()),
        "perdidas": faltan,
        "sobrantes": sobran,
    }


def en_orden(palabras_pagina: List[str], contador: Counter) -> List[str]:
    """Las palabras del contador en el orden en que aparecen en la página."""
    quedan = Counter(contador)
    resultado = []
    for palabra in palabras_pagina:
        if quedan[palabra] > 0:
            quedan[palabra] -= 1
            resultado.append(palabra)
    return resultado


def palabras_descartadas(pagina: pymupdf.Page, banda_pie: Optional[float] = None) -> Tuple[List[str], List[str]]:
    """
    Palabras que el extractor descarta a propósito: (ocultas, giradas).

    Ocultas son las de los bloques pintados antes que la imagen de fondo a página
    completa, que las tapa. Giradas, las de las líneas que no son horizontales.
    """
    bloques = pagina.get_text("dict")["blocks"]
    area_pagina = pagina.rect.width * pagina.rect.height

    fondo = -1
    for i, bloque in enumerate(bloques):
        x0, y0, x1, y1 = bloque["bbox"]
        if bloque["type"] == 1 and (x1 - x0) * (y1 - y0) > 0.9 * area_pagina:
            fondo = i

    ocultas: List[str] = []
    giradas: List[str] = []
    for i, bloque in enumerate(bloques):
        if bloque["type"] != 0:
            continue
        for linea in bloque.get("lines", []):
            texto = "".join(s["text"] for s in linea["spans"])
            if i < fondo or (banda_pie is not None and linea["bbox"][1] >= banda_pie):
                ocultas.extend(palabras(texto))
            elif abs(linea["dir"][0] - 1) > 0.01:
                giradas.extend(palabras(texto))

    return ocultas, giradas


def clave_titulo(texto: str) -> str:
    """Título reducido a sus palabras, para comparar sin mayúsculas ni puntuación."""
    return " ".join(palabras(texto))


def comprobar_marcador(titulo: str, registros_pagina: List[Dict[str, Any]]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Busca un marcador entre los registros de su página.

    Returns:
        Tuple[str, Optional[Dict]]: Estado y el registro que lo justifica:
            "exacto": hay un encabezado con ese mismo texto.
            "parcial": hay un encabezado que contiene el título, o al revés.
            "otro tipo": el título está en la página, pero no como encabezado.
            "no encontrado": el título no aparece en la página.
    """
    clave = clave_titulo(titulo)
    encabezados = [r for r in registros_pagina if r["tipo"] == "encabezado"]

    for reg in encabezados:
        if clave_titulo(reg["texto"]) == clave:
            return "exacto", reg

    for reg in encabezados:
        clave_reg = clave_titulo(reg["texto"])
        if clave_reg and (clave in clave_reg or clave_reg in clave):
            return "parcial", reg

    for reg in registros_pagina:
        if reg["tipo"] != "encabezado" and clave in clave_titulo(reg["texto"]):
            return "otro tipo", reg

    return "no encontrado", None


def leer_registros(ruta_jsonl: Path) -> Dict[int, List[Dict[str, Any]]]:
    """Registros del JSONL agrupados por página del PDF."""
    por_pagina: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    with open(ruta_jsonl, encoding="utf-8") as f:
        for linea in f:
            if linea.strip():
                registro = json.loads(linea)
                por_pagina[registro["pagina_pdf"]].append(registro)
    return por_pagina


def verificar_pdf(ruta: Path, ruta_jsonl: Path) -> Dict[str, Any]:
    """
    Compara un PDF con su JSONL, página a página, y revisa sus marcadores.

    Args:
        ruta (Path): Ruta del PDF.
        ruta_jsonl (Path): JSONL generado por extract.py para ese PDF.

    Returns:
        Dict[str, Any]: "paginas" (una entrada por página comparada), "marcadores"
            (una por marcador dentro del rango) y los totales del documento.
    """
    config = cargar_config(ruta)
    registros = leer_registros(ruta_jsonl)

    paginas: List[Dict[str, Any]] = []
    marcadores: List[Dict[str, Any]] = []

    with pymupdf.open(ruta) as doc:
        inicio, fin = config.get("paginas_incluidas", [1, None])
        fin = fin or len(doc)

        for pagina in doc.pages(inicio - 1, fin):
            numero = pagina.number + 1

            if pagina_excluida(numero, config):
                continue
        
            referencia = [p for palabra in pagina.get_text("words") for p in palabras(palabra[4])]
            extraidas = [p for reg in registros.get(numero, []) for p in palabras(reg["texto"])]
            ocultas, giradas = palabras_descartadas(pagina, config.get("banda_pie_pt"))

            resultado = comparar_pagina(referencia, extraidas, ocultas, giradas)
            resultado["pagina"] = numero
            resultado["ejemplos_perdidas"] = en_orden(referencia, resultado["perdidas"])[:MAX_EJEMPLOS]
            resultado["ejemplos_sobrantes"] = en_orden(extraidas, resultado["sobrantes"])[:MAX_EJEMPLOS]
            resultado["perdidas"] = sum(resultado["perdidas"].values())
            resultado["sobrantes"] = sum(resultado["sobrantes"].values())
            paginas.append(resultado)

        for nivel, titulo, numero in doc.get_toc():
            if not inicio <= numero <= fin or pagina_excluida(numero, config):
                continue
            estado, reg = comprobar_marcador(titulo, registros.get(numero, []))
            marcadores.append({
                "nivel": nivel,
                "titulo": titulo,
                "pagina": numero,
                "estado": estado,
                "registro": reg,
            })

    totales = {clave: sum(p[clave] for p in paginas)
               for clave in ("referencia", "ocultas", "giradas", "perdidas", "sobrantes")}

    # La cobertura se mide sobre lo que el extractor debía conservar.
    esperadas = totales["referencia"] - totales["ocultas"] - totales["giradas"]
    totales["cobertura"] = 100 * (1 - totales["perdidas"] / esperadas) if esperadas else 100.0

    return {
        "pdf": ruta.name,
        "n_paginas": len(paginas),
        "paginas": paginas,
        "marcadores": marcadores,
        "estados": Counter(m["estado"] for m in marcadores),
        **totales,
    }


def escribir_informe(resultado: Dict[str, Any], directorio_salida: Path) -> Path:
    """Escribe informe.md con los totales y las páginas y marcadores que no cuadran."""
    lineas: List[str] = [
        f"# Verificación de {resultado['pdf']}",
        "",
        "## Palabras",
        "",
        f"- Páginas comparadas: {resultado['n_paginas']}",
        f"- Palabras en el PDF: {resultado['referencia']}",
        f"- Descartadas a propósito: {resultado['ocultas']} ocultas bajo el fondo, {resultado['giradas']} giradas",
        f"- Perdidas sin explicación: {resultado['perdidas']}",
        f"- Sobrantes (duplicadas): {resultado['sobrantes']}",
        f"- Cobertura: {resultado['cobertura']:.2f} %",
        "",
    ]

    con_diferencias = [p for p in resultado["paginas"] if p["perdidas"] or p["sobrantes"]]
    if con_diferencias:
        lineas += [
            f"Páginas con diferencias: {len(con_diferencias)}. "
            f"Las palabras van en el orden en que aparecen en la página (máximo {MAX_EJEMPLOS}).",
            "",
            "| Pág. PDF | Perdidas | Sobrantes | Palabras perdidas | Palabras sobrantes |",
            "|---|---|---|---|---|",
        ]
        for p in con_diferencias:
            lineas.append(
                f"| {p['pagina']} | {p['perdidas']} | {p['sobrantes']} | "
                f"{' '.join(p['ejemplos_perdidas'])} | {' '.join(p['ejemplos_sobrantes'])} |"
            )
    else:
        lineas.append("Ninguna página tiene diferencias.")

    lineas += ["", "## Marcadores", ""]
    marcadores = resultado["marcadores"]
    if marcadores:
        estados = resultado["estados"]
        lineas += [
            f"Marcadores dentro del rango: {len(marcadores)} · exactos: {estados['exacto']} · "
            f"parciales: {estados['parcial']} · como otro tipo: {estados['otro tipo']} · "
            f"no encontrados: {estados['no encontrado']}.",
            "",
        ]
        pendientes = [m for m in marcadores if m["estado"] != "exacto"]
        if pendientes:
            lineas += [
                "| Pág. PDF | Nivel | Marcador | Estado | Registro encontrado |",
                "|---|---|---|---|---|",
            ]
            for m in pendientes:
                reg = m["registro"]
                encontrado = f"{reg['tipo']}: {reg['texto'][:70]}".replace("|", "/").replace("\n", " ") if reg else ""
                lineas.append(f"| {m['pagina']} | {m['nivel']} | {m['titulo']} | {m['estado']} | {encontrado} |")
    else:
        lineas.append("El PDF no tiene marcadores en el rango de páginas: no hay nada que comprobar.")

    destino = directorio_salida / Path(resultado["pdf"]).stem / "informe.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    logger.info("Informe guardado en %s", destino)
    return destino


def escribir_informe_general(resultados: List[Dict[str, Any]], directorio_salida: Path) -> Path:
    """Una fila por PDF con los totales de las dos comprobaciones."""
    lineas: List[str] = [
        f"# Verificación de la extracción ({datetime.now():%d/%m/%Y %H:%M})",
        "",
        "| PDF | Páginas | Palabras | Ocultas | Giradas | Perdidas | Sobrantes | Cobertura % | "
        "Marcadores | Exactos | Parciales | Otro tipo | No encontrados |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(resultados, key=lambda r: r["pdf"]):
        estados = r["estados"]
        lineas.append(
            f"| {r['pdf']} | {r['n_paginas']} | {r['referencia']} | {r['ocultas']} | {r['giradas']} | "
            f"{r['perdidas']} | {r['sobrantes']} | {r['cobertura']:.2f} | {len(r['marcadores'])} | "
            f"{estados['exacto']} | {estados['parcial']} | {estados['otro tipo']} | {estados['no encontrado']} |"
        )

    destino = directorio_salida / "informe_general.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    logger.info("Informe general guardado en %s", destino)
    return destino


def main() -> None:
    """Verifica todos los PDF de data/pdf que tengan JSONL en data/bloques."""
    entrada = ruta_datos("pdf")
    bloques = ruta_datos("bloques")
    salida = ruta_datos("verificacion")

    resultados = []
    for ruta in sorted(entrada.glob("*.pdf")):
        ruta_jsonl = bloques / f"{ruta.stem}.jsonl"
        if not ruta_jsonl.exists():
            logger.warning("Falta %s: ejecuta antes python -m ingest.extract", ruta_jsonl)
            continue
        try:
            resultado = verificar_pdf(ruta, ruta_jsonl)
        except Exception as e:
            # Un PDF que falla no detiene el resto.
            logger.error("Error al verificar %s: %s", ruta.name, e)
            continue

        escribir_informe(resultado, salida)
        resultados.append(resultado)
        logger.info(
            "%s: cobertura %.2f %%, %d perdidas, %d sobrantes",
            ruta.name, resultado["cobertura"], resultado["perdidas"], resultado["sobrantes"],
        )

    if resultados:
        escribir_informe_general(resultados, salida)


if __name__ == "__main__":
    main()
