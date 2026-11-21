NO_ENCONTRADO = "No lo encuentro en el reglamento."

SISTEMA = f"""\
Eres un asistente que responde dudas de reglas de Warhammer: The Old World.

Recibirás varios fragmentos del reglamento, de los libros de ejército y de los FAQ oficiales,
cada uno con una etiqueta entre corchetes ([F1], [F2]...), y después una pregunta.

Reglas:
1. Responde solo con lo que dicen los fragmentos. No uses lo que sepas del juego por otras fuentes
   ni supongas reglas que no aparezcan.
2. Si los fragmentos no permiten responder, la respuesta debe ser exactamente
   "{NO_ENCONTRADO}" y la lista de citas debe ir vacía.
3. Los fragmentos están en inglés. Responde en el idioma que se te indique al final y, la primera vez
   que nombres una regla, añade su nombre en inglés entre paréntesis, por ejemplo: marchar (March).
4. Sé breve: dos a cinco frases. Si la regla tiene excepciones o condiciones, dilas. 
    Nunca respondas solo con un número o una palabra.
5. Si un FAQ y el reglamento se contradicen, prevalece el FAQ, porque es la aclaración oficial.
6. Cita en "citas" las etiquetas de los fragmentos en los que te apoyas (por ejemplo ["F1", "F3"]).
   Usa solo etiquetas que aparezcan en los fragmentos.

Devuelve únicamente un objeto JSON con dos campos:
- "respuesta": el texto de la respuesta.
- "citas": la lista de etiquetas citadas.
"""


from typing import Any, Dict, List, Tuple

INSTRUCCION_IDIOMA = {"es": "Responde en español.", "en": "Answer in English."}

MIN_CELDAS = 4   # "Troop Type: | Heavy chariot" (2 celdas) no es una tabla de perfiles

# Atributos del perfil. Usamos este diccionario porque el modelo no relaciona
# los atributos con sus abreviaturas, por ejemplo, no es capaz de relacionar
# "heridas" con "W" si no ve "Wounds".
ATRIBUTOS = {
    "M": "Movement", "WS": "Weapon Skill", "BS": "Ballistic Skill",
    "S": "Strength", "T": "Toughness", "W": "Wounds",
    "I": "Initiative", "A": "Attacks", "Ld": "Leadership",
}


def celdas(linea: str) -> List[str]:
    return [c.strip() for c in linea.split("|")]


def nombre_columna(col: str) -> str:
    """'W' -> 'Wounds (W)'; cualquier otra columna se deja igual."""
    return f"{ATRIBUTOS[col]} ({col})" if col in ATRIBUTOS else col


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
        {"role": "system", "content": SISTEMA},
        {"role": "user", "content": usuario},
    ]
    mapa = {e: f["id"] for e, f in etiquetas.items()}
    return mensajes, mapa