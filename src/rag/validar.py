from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from rag.esquema import RespuestaReglas
from rag.prompt import FRASES_NO_ENCONTRADO

CAMPOS_CITA = ("documento", "pagina_inicio", "pagina_fin", "seccion_txt", "texto")


def _normalizar(texto: str) -> str:
    """Para comparar con la frase RF6."""
    return texto.strip().casefold().rstrip(".").strip()


def es_no_encontrado(respuesta: str) -> bool:
    """True si el LLM contestó la frase de "no encontrado" en cualquiera de los idiomas."""
    return any(_normalizar(respuesta) == _normalizar(f) for f in FRASES_NO_ENCONTRADO.values())


def sin_informacion(motivo: Optional[str] = None,
                    respuesta_descartada: Optional[str] = None,
                    idioma: str = "es") -> Dict[str, Any]:
    return {
        "respuesta": FRASES_NO_ENCONTRADO[idioma],
        "encontrada": False,
        "citas": [],
        "avisos": [motivo] if motivo else [],
        "respuesta_descartada": respuesta_descartada,        
    }


def validar(contenido: str, mapa: Dict[str, str],
            fragmentos: List[Dict[str, Any]],
            idioma: str = "es") -> Dict[str, Any]:
    """
    contenido: JSON devuelto por el LLM.
    mapa: etiqueta -> id del fragmento ({"F1": "uuid", ...}), de construir_mensajes.
    fragmentos: los fragmentos que se pusieron en el prompt.
    """
    # En primer lugar, parseamos el json para comprobar que esté bien formado.
    try:
        salida = RespuestaReglas.model_validate_json(contenido)
    except ValidationError:
        return sin_informacion("json_invalido", idioma=idioma)

    avisos: List[str] = []

    # Normalizamos el contenido
    citas = list(dict.fromkeys(c.strip().upper() for c in salida.citas))

    # Descartamos las posibles citas que no estén en los fragmentos del prompt
    validas = [c for c in citas if c in mapa]
    avisos += [f"cita_invalida:{c}" for c in citas if c not in mapa]

    # El modelo dice que no lo encuentra y no tiene citas
    if es_no_encontrado(salida.respuesta):
        if validas:
            avisos.append("rf6_con_citas")
        resultado = sin_informacion(idioma=idioma)
        resultado["avisos"] = avisos
        return resultado

    # La respuesta no tiene ninguna cita válida - no tiene base -> RF6
    if not validas:
        resultado = sin_informacion("sin_citas", respuesta_descartada=salida.respuesta, idioma=idioma)
        resultado["avisos"] = avisos + resultado["avisos"]
        return resultado

    # Traducimos las etiquetas a fragmentos
    por_id = {f["id"]: f for f in fragmentos}
    citas_traducidas = []
    for etiqueta in validas:
        frag = por_id[mapa[etiqueta]]
        citas_traducidas.append({"etiqueta": etiqueta, "id": frag["id"],
                                 **{k: frag.get(k) for k in CAMPOS_CITA}})

    return {
        "respuesta": salida.respuesta.strip(),
        "encontrada": True,
        "citas": citas_traducidas,
        "avisos": avisos,
        "respuesta_descartada": None,
    }