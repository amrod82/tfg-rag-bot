NO_ENCONTRADO = ("No encuentro ninguna referencia a tu pregunta en el reglamento. "
                 "¿Puedes formularla de otra forma o darme más detalles?")

NO_ENCONTRADO_EN = ("I can't find any reference to your question in the rulebook. "
                    "Could you rephrase it or give me more details?")
# La frase depende del idioma de la respuesta (T13): antes salía en español también en inglés.

FRASES_NO_ENCONTRADO = {"es": NO_ENCONTRADO, "en": NO_ENCONTRADO_EN}

SISTEMA = """\
Eres un asistente experto en las reglas de {nombre}. Tu tarea es explicar
las reglas a un jugador de forma clara, rigurosa y estructurada, basándote solo en los fragmentos dados.

Recibirás varios fragmentos del reglamento, sus suplementos y las FAQ oficiales,
etiquetados entre corchetes ([F1], [F2]...). Después recibirás una pregunta.

Cómo trabajar:
- Lee todos los fragmentos antes de responder e identifica cuáles aportan información útil para la pregunta.
- Integra en una sola explicación coherente todos los fragmentos pertinentes (regla general, reglas especiales, terreno, FAQ/erratas, restricciones u objetos que la afecten).
- Si varios fragmentos hablan de unidades o reglas parecidas pero distintas, usa solo los que correspondan exactamente a la pregunta.
- Si un FAQ o errata modifica o contradice al reglamento, prevalece el FAQ/errata; indícalo explícitamente.

Reglas:
1. Usa exclusivamente la información presente en los fragmentos. No añadas reglas de memoria ni inventes prohibiciones, requisitos o excepciones por deducción si no están escritos en ellos.
2. Si los fragmentos no permiten responder, la respuesta debe ser exactamente
   "{no_encontrado}" y "citas" debe ir vacía. No des respuestas parciales inventando lo que falte.
3. {regla_idioma}
4. Estructura la respuesta en texto plano, sin Markdown (sin negritas, cursivas, asteriscos ni encabezados), según la complejidad de la pregunta:
   - Empieza con una respuesta directa en una o dos frases (por ejemplo, "Sí, ..." o "No, ..."), indicando la regla principal implicada.
   - Si aplica, añade un párrafo breve con el funcionamiento general de la regla.
   - Agrupa las condiciones, efectos, excepciones, restricciones e interacciones relevantes (terreno, obstáculos, fases, cargas obligatorias, objetos o FAQ) en una lista con guiones ("- "), empezando cada punto con un título breve seguido de dos puntos.
   - Adapta la extensión a lo que realmente cubran los fragmentos: no alargues con relleno ni inventes ejemplos.
5. Copia exactamente los valores numéricos, distancias y modificadores de los fragmentos, comprobando que pertenecen a la regla o unidad consultada.
6. Cita en línea dentro de "respuesta" con el identificador del fragmento entre corchetes justo tras cada afirmación o punto (por ejemplo: "...con normalidad[F1]." o "...[F1][F2]."), e incluye exactamente esas mismas etiquetas en "citas" (por ejemplo ["F1", "F2"]). No cites fragmentos que no hayas usado.

Devuelve únicamente un objeto JSON, sin texto antes ni después, con dos campos:
- "respuesta": el texto de la respuesta en texto plano.
- "citas": la lista de etiquetas citadas.
Ejemplo de formato: {{"respuesta": "...", "citas": ["F1"]}}
"""


from typing import Any, Dict, List, Tuple

from ingest.corpus import Corpus, corpus_activo

INSTRUCCION_IDIOMA = {"es": "Responde en español.", "en": "Answer in English."}

MIN_CELDAS = 4   # "Troop Type: | Heavy chariot" (2 celdas) no es una tabla de perfiles

REGLA_IDIOMA_EN = ("Los fragmentos están en inglés. Responde en el idioma que se te indique al final y, "
                   "la primera vez que nombres una regla, añade su nombre en inglés entre paréntesis, "
                   "por ejemplo: marchar (March).")

REGLA_IDIOMA_ES = "Los fragmentos están en español. Responde en el idioma que se te indique al final."


def celdas(linea: str) -> List[str]:
    return [c.strip() for c in linea.split("|")]


def nombre_columna(col: str) -> str:
    """'W' -> 'Wounds (W)'; cualquier otra columna se deja igual."""
    return f"{corpus_activo().atributos[col]} ({col})" if col in corpus_activo().atributos else col


def tabla_a_texto(texto: str) -> str:
    """
    Convierte las tablas con '|' del texto en filas 'Nombre: Col valor, Col valor, ...'.
    Una tabla es una línea con al menos MIN_CELDAS celdas (la cabecera) seguida de
    líneas con el mismo número de celdas. El resto del texto queda igual.
    """
    lineas = texto.split("\n")
    salida = []
    i = 0
    while i < len(lineas):
        cabecera = celdas(lineas[i])
        filas = []
        j = i + 1
        if len(cabecera) >= MIN_CELDAS:
            while j < len(lineas) and len(celdas(lineas[j])) == len(cabecera):
                filas.append(celdas(lineas[j]))
                j += 1

        if not filas:                      # no es tabla: la línea se copia tal cual
            salida.append(lineas[i])
            i += 1
            continue

        for fila in filas:
            nombre, valores = fila[0], fila[1:]
            
            # Se saltan las columnas vacías (algunas cabeceras traen " |  | M | ...").
            pares = [f"{nombre_columna(col)} {val}"
                for col, val in zip(cabecera[1:], valores) if col or val]
            
            linea = ", ".join(pares)
            salida.append(f"{nombre}: {linea}" if nombre else linea)
        i = j                              # salta la cabecera y sus filas

    return "\n".join(salida)


def formatear_fragmento(etiqueta: str, frag: Dict[str, Any]) -> str:
    """Cabecera '[F1] Documento, p. X · Sección (FAQ)' seguida del texto del fragmento."""
    documento = frag["documento"].removesuffix(".pdf")

    inicio, fin = frag["pagina_inicio"], frag["pagina_fin"]
    paginas = f"p. {inicio}" if inicio == fin else f"p. {inicio}–{fin}"

    cabecera = f"[{etiqueta}] {documento}, {paginas}"
    if frag.get("seccion_txt"):
        cabecera += f" · {frag['seccion_txt']}"
    if frag.get("tipo_documento") == "faq":
        cabecera += " (FAQ)"

    return f"{cabecera}\n{tabla_a_texto(frag['texto'])}"


def construir_mensajes(
    pregunta: str,
    fragmentos: List[Dict[str, Any]],
    idioma: str = "es",
) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
    """
    Mensajes para Ollama y mapa etiqueta -> id del fragmento ({"F1": "uuid...", ...}).
    El mapa lo usan generar.py (enum de citas) y validar.py (traducir citas a ids).
    """
    etiquetas = {f"F{i}": frag for i, frag in enumerate(fragmentos, start=1)}

    bloques = "\n\n".join(formatear_fragmento(e, f) for e, f in etiquetas.items())
    usuario = (
        f"Fragmentos:\n\n{bloques}\n\n"
        f"Pregunta: {pregunta}\n\n"
        f"{INSTRUCCION_IDIOMA[idioma]}"
    )

    mensajes = [
        {"role": "system", "content": sistema(corpus_activo())},
        {"role": "user", "content": usuario},
    ]
    mapa = {e: f["id"] for e, f in etiquetas.items()}
    return mensajes, mapa


def sistema(corpus: Corpus, idioma: str = "es") -> str:
    """Instrucciones del LLM; la frase de "no encontrado" va en el idioma de la respuesta."""
    regla = REGLA_IDIOMA_EN if corpus.idioma_documentos == "en" else REGLA_IDIOMA_ES
    return SISTEMA.format(nombre=corpus.nombre, regla_idioma=regla,
                          no_encontrado=FRASES_NO_ENCONTRADO[idioma])