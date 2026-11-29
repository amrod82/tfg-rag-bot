from rag.formato import formatear_cita

CITA = {"etiqueta": "F1", "documento": "Rulebook.pdf", "pagina_inicio": 174, "pagina_fin": 174,
        "seccion_txt": "Universal Special Rules > Move Through Cover", "texto": "A" * 300}

def test_formatear_cita_sin_limite():
    assert formatear_cita(CITA).endswith("A" * 300)

def test_formatear_cita_recorta():
    salida = formatear_cita(CITA, max_texto=200)
    assert salida.endswith("A" * 200 + "…")

def test_formatear_cita_texto_corto_sin_puntos():
    corta = {**CITA, "texto": "Breve"}
    assert formatear_cita(corta, max_texto=200).endswith("Breve")