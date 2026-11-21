from pydantic import BaseModel, Field

class RespuestaReglas(BaseModel):
    respuesta: str = Field(description="Respuesta basada en los fragmentos o la frase exacta RF6. Respuesta en frases completas que nombren la unidad o regla y el valor, nunca solo un número.")
    citas: list[str] = Field(description="Etiquetas de los fragmentos usados, ej. ['F1', 'F3'].")