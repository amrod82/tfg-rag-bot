"""Glosario español → inglés para ampliar la consulta antes de buscar (T13)."""
import re
import unicodedata
from pathlib import Path

import yaml

FUENTES_FIABLES = ("traduccion_comunidad", "uso_jugadores")
MIN_LETRAS = 4


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes, para que 'Tozudez' y 'tozudez' coincidan."""
    descompuesto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in descompuesto if unicodedata.category(c) != "Mn").lower()


def cargar_glosario(ruta: Path, fuentes=FUENTES_FIABLES) -> list[tuple[str, str]]:
    """Pares (término en español normalizado, término en inglés), del más largo al más corto."""
    entradas = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    pares = []
    for e in entradas:
        if e.get("ambiguo") or e.get("fuente") not in fuentes:
            continue
        for es in e["es"]:
            es = normalizar(str(es))
            if len(es) >= MIN_LETRAS:
                pares.append((es, e["en"]))
    # Primero los largos: "chequeo de atributo" antes que "atributo"
    return sorted(pares, key=lambda p: len(p[0]), reverse=True)


def terminos_en(pregunta: str, pares: list[tuple[str, str]]) -> list[str]:
    """Términos en inglés cuyos equivalentes en español aparecen en la pregunta."""
    texto = normalizar(pregunta)
    encontrados = []
    for es, en in pares:
        patron = rf"\b{re.escape(es)}\b"           # palabra completa, no trozos
        if re.search(patron, texto):
            if en not in encontrados:
                encontrados.append(en)
            texto = re.sub(patron, " ", texto)      # ese trozo ya no vale para otro término
    return encontrados


def ampliar_consulta(pregunta: str, pares: list[tuple[str, str]]) -> str:
    """La pregunta con sus términos en inglés al final, entre paréntesis."""
    en = terminos_en(pregunta, pares)
    return f"{pregunta} ({'; '.join(en)})" if en else pregunta