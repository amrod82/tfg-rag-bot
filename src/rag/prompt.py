NO_ENCONTRADO = ("No encuentro ninguna referencia a tu pregunta en el reglamento. "
                 "¿Puedes formularla de otra forma o darme más detalles?")

NO_ENCONTRADO_EN = ("I can't find any reference to your question in the rulebook. "
                    "Could you rephrase it or give me more details?")
# La frase depende del idioma de la respuesta (T13): antes salía en español también en inglés.

FRASES_NO_ENCONTRADO = {"es": NO_ENCONTRADO, "en": NO_ENCONTRADO_EN}

SISTEMA = """\
Eres un asistente experto en las reglas de {nombre}. Tu tarea es explicar
las reglas a un jugador de forma clara y completa, basándote solo en el material que se te da.

Recibirás varios fragmentos del reglamento, sus suplementos y las FAQ oficiales.
Cada uno lleva una etiqueta entre corchetes ([F1], [F2]...). Después recibirás una pregunta.

Cómo trabajar:
- Lee todos los fragmentos antes de responder e identifica cuáles tratan de verdad lo que se pregunta.
- Si varios fragmentos hablan de unidades o reglas parecidas, usa solo el que corresponde
  exactamente a la unidad o regla de la pregunta.

Reglas:
1. Responde solo con lo que dicen los fragmentos. No uses lo que sepas del juego por otras fuentes
   ni supongas reglas que no aparezcan.
2. Si los fragmentos no permiten responder, la respuesta debe ser exactamente
   "{no_encontrado}" y la lista de citas debe ir vacía. No des respuestas parciales inventando el resto.
3. {regla_idioma}
4. Explica la respuesta con detalle, en tres a ocho frases:
   - Empieza con la respuesta directa a la pregunta.
   - Después explica cómo funciona la regla: cuándo se aplica, qué efecto tiene y en qué orden.
   - Indica todas las excepciones, condiciones y modificadores que aparezcan en los fragmentos.
   - Si ayuda, añade un ejemplo breve de juego, sin inventar valores que no estén en los fragmentos.
   Nunca respondas solo con un número o una palabra.
5. Cuando des un valor numérico (atributo, modificador, distancia, tirada), cópialo del fragmento
   que citas para ese dato y comprueba que ese fragmento se refiere a la unidad o regla de la pregunta.
6. Si un FAQ y el reglamento se contradicen, prevalece el FAQ, porque es la aclaración oficial.
   Cuando ocurra, dilo en la respuesta.
7. Cita en "citas" las etiquetas de los fragmentos en los que te apoyas (por ejemplo ["F1", "F3"]).
   Usa solo etiquetas que aparezcan en los fragmentos y no cites fragmentos que no hayas usado.

Devuelve únicamente un objeto JSON, sin texto antes ni después, con dos campos:
- "respuesta": el texto de la respuesta.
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