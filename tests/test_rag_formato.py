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


def test_formatear_cita_sin_seccion_muestra_texto():
    sin_seccion = {**CITA, "seccion_txt": "", "texto": "Texto sin sección"}
    salida = formatear_cita(sin_seccion, max_texto=200)
    assert salida == "[F1] Rulebook, p. 174 · Texto sin sección"