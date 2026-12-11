"""
Pruebas unitarias para eval.informe: capas, citas y resúmenes (sin GPU).

Los registros son inventados y tienen la misma forma que los de eval.respuestas. Todas las
preguntas usan "numeracion": "impresa", así que la página esperada es la que se escribe
(acierta() no aplica desfase) y el resultado no depende de config/corpus/tow/documentos.yaml.
"""
import pytest

from eval.informe import capa, cita_correcta, latencia, resumen_dentro, resumen_fuera, resumen_juez

RULEBOOK = "Warhammer The Old World - Rulebook.pdf"
LIBRO = "Warhammer: The Old World (reglamento)"   # LIBRO_A_DOCUMENTO lo traduce a RULEBOOK


def reg(conjunto="reglamento", encontrada=True, avisos=(), paginas=(100,), citas=(), categoria=None):
    """Registro de evaluación; por defecto, una pregunta del reglamento respondida cuya página esperada es la 100."""
    return {"conjunto": conjunto, "encontrada": encontrada, "avisos": list(avisos),
            "libro": LIBRO, "numeracion": "impresa", "paginas": list(paginas),
            "citas": list(citas), "categoria": categoria}


def cita(pagina):
    """Cita del bot a una sola página del reglamento."""
    return {"documento": RULEBOOK, "pagina_inicio": pagina, "pagina_fin": pagina}


def test_capa():
    # Respondida: no la frenó nada.
    assert capa(reg()) is None
    # Cada aviso señala la capa que la frenó.
    assert capa(reg(encontrada=False, avisos=["umbral"])) == "umbral"
    assert capa(reg(encontrada=False, avisos=["json_invalido"])) == "json"
    # Los avisos con sufijo (cita_invalida:F7) no confunden la comparación: "in" compara cadenas enteras.
    assert capa(reg(encontrada=False, avisos=["cita_invalida:F7", "sin_citas"])) == "sin_citas"
    # Sin respuesta y sin ninguno de esos avisos: el propio LLM contestó NO_ENCONTRADO.
    assert capa(reg(encontrada=False)) == "llm"


def test_cita_correcta():
    # La página esperada es la 100 (valor por defecto de reg()).
    assert cita_correcta(reg(citas=[cita(100)]))
    assert not cita_correcta(reg(citas=[cita(50)]))
    # Sin citas, any([]) es False.
    assert not cita_correcta(reg(citas=[]))


def test_resumen_dentro():
    regs = [
        reg(citas=[cita(100)]),                       # cita buena
        reg(citas=[cita(50)]),                        # cita mala
        reg(citas=[cita(100), cita(50)]),             # una buena y una mala: cuenta como cita correcta
        reg(encontrada=False, avisos=["umbral"]),     # abstención falsa (no se respondió)
    ]
    s = resumen_dentro(regs)
    assert s["n"] == 4
    assert s["respondidas"] == pytest.approx(3 / 4)     # 3 respondidas de 4
    assert s["cita_correcta"] == pytest.approx(2 / 3)   # 1.ª y 3.ª citan bien, de las 3 respondidas
    assert s["util"] == pytest.approx(2 / 4)            # esas mismas 2, pero sobre las 4 preguntas
    assert s["precision_citas"] == pytest.approx(2 / 4) # 4 citas en total (1 + 1 + 2), aciertan 2
    assert dict(s["abstencion_falsa"]) == {"umbral": 1}


def test_resumen_dentro_sin_respuestas():
    # Si un modelo no responde ninguna, las fracciones sobre respondidas y citas valen 0, sin ZeroDivisionError.
    s = resumen_dentro([reg(encontrada=False, avisos=["umbral"])])
    assert s["respondidas"] == 0.0
    assert s["cita_correcta"] == 0.0
    assert s["precision_citas"] == 0.0


def test_resumen_fuera():
    regs = [
        reg(conjunto="fuera", categoria="ajena", encontrada=False, avisos=["umbral"]),
        reg(conjunto="fuera", categoria="ajena", encontrada=False, avisos=["umbral"]),
        reg(conjunto="fuera", categoria="inexistente", encontrada=True),   # respondió: abstención fallida
        reg(conjunto="reglamento"),                                         # no es de fuera: se ignora
    ]
    s = resumen_fuera(regs)
    # Fuera de dominio lo correcto es abstenerse.
    assert s["ajena"]["n"] == 2 and s["ajena"]["abstencion"] == 1.0
    assert dict(s["ajena"]["capas"]) == {"umbral": 2}
    assert s["inexistente"]["abstencion"] == 0.0
    assert dict(s["inexistente"]["capas"]) == {None: 1}      # None = respondió
    # Una categoría sin registros no rompe el resumen.
    assert s["otro_juego"]["n"] == 0 and s["otro_juego"]["abstencion"] == 0.0


def test_resumen_juez():
    regs = [reg(), reg(), reg(), reg(encontrada=False, avisos=["umbral"])]
    for r, nota in zip(regs, (2, 1, 0)):
        r["juicio"] = {"nota": nota, "motivo": "", "modelo": "x"}
    j = resumen_juez(regs)
    assert j["juzgadas"] == 3
    assert j["correcta"] == pytest.approx(1 / 3)
    assert j["media"] == pytest.approx(1.0)               # (2 + 1 + 0) / 3
    assert j["correctas_total"] == pytest.approx(1 / 4)   # 1 correcta de 4 preguntas


def test_resumen_dentro_ignora_sin_paginas_en_citas():
    regs = [
        reg(citas=[cita(100)]),
        reg(paginas=[], citas=[cita(50)]),   # sin páginas esperadas: no penaliza cita_correcta/precision
    ]
    s = resumen_dentro(regs)
    assert s["n"] == 2
    assert s["respondidas"] == 1.0
    assert s["cita_correcta"] == 1.0
    assert s["util"] == 1.0
    assert s["precision_citas"] == 1.0


def test_latencia_casos_borde():
    # Un solo registro (o ninguno con LLM): no debe lanzar StatisticsError
    uno = [{"tiempos": {"total": 1.5}}]
    assert latencia(uno) == {"total_mediana": 1.5, "total_p90": 1.5, "llm_mediana": 0.0, "llm_p90": 0.0}

    dos = [{"tiempos": {"total": 5.0}}, {"tiempos": {"total": 2.0, "llm": 1.2}}]
    assert latencia(dos) == {"total_mediana": 2.0, "total_p90": 2.0, "llm_mediana": 1.2, "llm_p90": 1.2}
