"""
Formato de la respuesta para el usuario: la respuesta y sus fuentes.

Lo usan las dos interfaces, rag.cli (línea de comandos) y bot.bot (Telegram).
"""
from typing import Any, Dict, Optional


def formatear_cita(cita: Dict[str, Any], max_texto: Optional[int] = None) -> str:
    """'[F1] Ravening Hordes, p. 71 · WARRIORS OF CHAOS ARMY LIST > Chaos Chariots · texto…'

    max_texto limita los caracteres del texto citado (None = entero).
    """
    documento = (cita.get("documento") or "").removesuffix(".pdf")
    inicio, fin = cita.get("pagina_inicio"), cita.get("pagina_fin")
    paginas = f"p. {inicio}" if inicio == fin else f"p. {inicio}–{fin}"
    texto = f"[{cita['etiqueta']}] {documento}, {paginas}"

    if cita.get("seccion_txt"):
        texto += f" · {cita['seccion_txt']}"
    extracto = cita.get("texto") or ""
    if extracto:
        if max_texto is not None and len(extracto) > max_texto:
            extracto = extracto[:max_texto].rstrip() + "…"
        texto += f" · {extracto}"
    return texto


def formatear_salida(resultado: Dict[str, Any], max_texto_cita: Optional[int] = None) -> str:
    """Texto que ve el usuario: la respuesta y, si las hay, las fuentes."""
    lineas = [resultado["respuesta"]]
    if resultado["citas"]:
        lineas += ["", "Fuentes:"] + [f"  {formatear_cita(c, max_texto_cita)}" for c in resultado["citas"]]
    return "\n".join(lineas)
