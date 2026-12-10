"""
Pruebas unitarias para ingest.chunk: fragmentación para RAG (reglamento y FAQ).
"""
import pytest

from ingest.chunk import (
    ChunkConfig,
    agrupar_bloques,
    agrupar_entradas,
    cerrar,
    cola_solape,
    construir_fragmento,
    es_inicio_entrada,
    resumir,
    tiene_contenido,
)


def test_es_inicio_entrada():
    # Pregunta de FAQ (debe empezar con 'Q:' seguido de espacio)
    assert es_inicio_entrada({"tipo": "parrafo", "texto": "Q: Can a unit charge...?"}) is True
    assert es_inicio_entrada({"tipo": "parrafo", "texto": "Q: Does this apply to all models?"}) is True
    assert es_inicio_entrada({"tipo": "parrafo", "texto": "Q:Does this apply?"}) is False  # Sin espacio tras Q:

    # Corrección / errata
    assert es_inicio_entrada({
        "tipo": "parrafo",
        "texto": "*Pillar of Fire: Change the third sentence as follows:",
    }) is True
    assert es_inicio_entrada({
        "tipo": "parrafo",
        "texto": "Shieldwall: Replace the rule with the following text.",
    }) is True

    # Párrafo normal de respuesta o explicación
    assert es_inicio_entrada({
        "tipo": "parrafo",
        "texto": "A: Yes, the unit may still declare a charge.",
    }) is False
    assert es_inicio_entrada({
        "tipo": "parrafo",
        "texto": "Units moving through water suffer a movement penalty.",
    }) is False

    # Tabla con errata en las primeras líneas
    assert es_inicio_entrada({
        "tipo": "tabla",
        "texto": "*Profile: Change Toughness to 4\nM WS BS S T W",
    }) is True


def test_cola_solape():
    grupo = [
        {"tipo": "parrafo", "texto": "Primero", "n_tokens": 30},
        {"tipo": "parrafo", "texto": "Segundo", "n_tokens": 40},
        {"tipo": "parrafo", "texto": "Tercero", "n_tokens": 50},
    ]
    # Objetivo 70: debe tomar "Tercero" (50) + "Segundo" (40) -> total 90 >= 70
    cola = cola_solape(grupo, objetivo=70)
    assert len(cola) == 2
    assert [r["texto"] for r in cola] == ["Segundo", "Tercero"]
    assert all(r.get("solape") is True for r in cola)

    # Si hay una tabla, no se incluye en la cola de solape
    grupo_con_tabla = [
        {"tipo": "parrafo", "texto": "Primero", "n_tokens": 30},
        {"tipo": "tabla", "texto": "Tabla", "n_tokens": 40},
    ]
    cola_tabla = cola_solape(grupo_con_tabla, objetivo=50)
    assert len(cola_tabla) == 0


def test_tiene_contenido():
    # Párrafo propio sin solape
    assert tiene_contenido([{"tipo": "parrafo", "solape": False}]) is True
    # Solo registros de solape
    assert tiene_contenido([{"tipo": "parrafo", "solape": True}]) is False
    # Solo encabezados
    assert tiene_contenido([{"tipo": "encabezado"}]) is False


def test_cerrar():
    grupos = []
    # Grupo que termina con un subtítulo colgante
    actual = [
        {"tipo": "parrafo", "texto": "Texto regla", "solape": False},
        {"tipo": "encabezado", "texto": "Subsección sin texto"},
    ]
    cerrar(grupos, actual, nuevos=2)
    assert len(grupos) == 1
    # El encabezado final debe haber sido podado
    assert len(grupos[0]) == 1
    assert grupos[0][0]["tipo"] == "parrafo"

    # Si nuevos == 0, no añade nada
    grupos_vacio = []
    cerrar(grupos_vacio, actual, nuevos=0)
    assert len(grupos_vacio) == 0


def test_agrupar_bloques_seccion_corte():
    config = ChunkConfig(objetivo_min=100, maximo=300, solape=50, nivel_corte=2)
    registros = [
        # Sección 1
        {"tipo": "encabezado", "nivel": 1, "ruta": ["Reglas"], "n_tokens": 10, "texto": "Reglas"},
        {"tipo": "parrafo", "nivel": None, "ruta": ["Reglas"], "n_tokens": 80, "texto": "P1"},
        {"tipo": "parrafo", "nivel": None, "ruta": ["Reglas"], "n_tokens": 80, "texto": "P2"},
        # Cambio a Sección 2 (nivel 1 <= nivel_corte): debe cortar sin solape
        {"tipo": "encabezado", "nivel": 1, "ruta": ["Combate"], "n_tokens": 10, "texto": "Combate"},
        {"tipo": "parrafo", "nivel": None, "ruta": ["Combate"], "n_tokens": 90, "texto": "P3"},
    ]
    grupos = agrupar_bloques(registros, config)
    assert len(grupos) == 2
    # El primer grupo contiene P1 y P2
    assert [r["texto"] for r in grupos[0]] == ["P1", "P2"]
    # El segundo grupo contiene P3
    assert [r["texto"] for r in grupos[1]] == ["P3"]


def test_agrupar_bloques_secciones_por_regla():
    # En "Universal Special Rules" cada encabezado de nivel 3 corta: un grupo por regla.
    config = ChunkConfig(objetivo_min=100, maximo=600, solape=50, nivel_corte=2)
    usr = ["Special Rules", "Universal Special Rules"]
    registros = [
        {"tipo": "encabezado", "nivel": 3, "ruta": usr + ["Fear"], "n_tokens": 2, "texto": "Fear"},
        {"tipo": "parrafo", "nivel": None, "ruta": usr + ["Fear"], "n_tokens": 80, "texto": "F1"},
        {"tipo": "encabezado", "nivel": 3, "ruta": usr + ["Fly (X)"], "n_tokens": 3, "texto": "Fly (X)"},
        {"tipo": "parrafo", "nivel": None, "ruta": usr + ["Fly (X)"], "n_tokens": 90, "texto": "F2"},
    ]
    # Sin la opción, las dos reglas caben en un grupo (el subtítulo entra como una línea más).
    assert len(agrupar_bloques(registros, config)) == 1
    grupos = agrupar_bloques(registros, config, secciones_por_regla=["Universal Special Rules"])
    assert [[r["texto"] for r in g] for g in grupos] == [["F1"], ["F2"]]


def test_agrupar_bloques_limite_tokens():
    # maximo=100: al superar el límite debe partir e inyectar solape si cabe
    config = ChunkConfig(objetivo_min=30, maximo=100, solape=30, nivel_corte=2)
    registros = [
        {"tipo": "parrafo", "nivel": None, "ruta": ["A"], "n_tokens": 40, "texto": "Bloque 1"},
        {"tipo": "parrafo", "nivel": None, "ruta": ["A"], "n_tokens": 30, "texto": "Bloque 2"},
        # Total en grupo 1: 70. Al llegar Bloque 3 (40): 70 + 40 = 110 > 100
        # Cola solape: Bloque 2 (30 tokens). Bloque 2 (30) + Bloque 3 (40) = 70 <= 100 (cabe con solape)
        {"tipo": "parrafo", "nivel": None, "ruta": ["A"], "n_tokens": 40, "texto": "Bloque 3"},
    ]
    grupos = agrupar_bloques(registros, config)
    assert len(grupos) == 2
    assert [r["texto"] for r in grupos[0]] == ["Bloque 1", "Bloque 2"]
    # El segundo grupo empieza con el solape de Bloque 2 seguido de Bloque 3
    assert any(r["texto"] == "Bloque 2" and r.get("solape") for r in grupos[1])
    assert any(r["texto"] == "Bloque 3" for r in grupos[1])


def test_agrupar_entradas_faq(muestra_faq_bloques):
    config = ChunkConfig(maximo=600)
    # Debe agrupar por pregunta o corrección (2 entradas: pregunta Q y corrección *Pillar)
    grupos = agrupar_entradas(muestra_faq_bloques, config)
    assert len(grupos) == 2

    # Entrada 1: Pregunta + Respuesta
    assert len(grupos[0]) == 2
    assert grupos[0][0]["texto"].startswith("Q:")
    assert grupos[0][1]["texto"].startswith("A:")

    # Entrada 2: Corrección
    assert len(grupos[1]) == 1
    assert grupos[1][0]["texto"].startswith("*Pillar of Fire")


def test_construir_fragmento(dummy_tokenizer):
    grupo = [
        {
            "pdf": "Forces of Fantasy.pdf",
            "ruta": ["Dwarfen Mountain Holds", "Special Rules", "Resolute"],
            "texto": "Resolute: A unit with this rule adds +1 S in combat.",
            "tipo": "parrafo",
            "pagina_impresa": 42,
            "pagina_pdf": 43,
            "orden": 10,
            "n_tokens": 14,
        },
        {
            "pdf": "Forces of Fantasy.pdf",
            "ruta": ["Dwarfen Mountain Holds", "Special Rules", "Relentless"],
            "texto": "Relentless: Units may march even if within 8 inches.",
            "tipo": "parrafo",
            "pagina_impresa": 42,
            "pagina_pdf": 43,
            "orden": 11,
            "n_tokens": 12,
        },
    ]
    metadata = {
        "version": "1.0.0",
        "tipo_documento": "libro_ejercito",
    }

    frag = construir_fragmento(grupo, metadata, dummy_tokenizer)
    # Prefijo común de secciones
    assert frag["seccion"] == ["Dwarfen Mountain Holds", "Special Rules"]
    assert frag["seccion_txt"] == "Dwarfen Mountain Holds > Special Rules"
    assert frag["documento"] == "Forces of Fantasy.pdf"
    assert frag["version"] == "1.0.0"
    assert frag["tipo_documento"] == "libro_ejercito"
    assert frag["pagina_inicio"] == 42
    assert frag["pagina_fin"] == 42
    assert frag["texto_embed"].startswith(
        "Dwarfen Mountain Holds > Special Rules\nResolute; Relentless\n\nResolute:")
    assert frag["id"] is not None


def test_resumir():
    config = ChunkConfig()
    fragmentos = [
        {
            "id": "id-1",
            "tipo": "texto",
            "n_tokens": 200,
            "tiene_tabla": False,
            "seccion": ["A"],
        },
        {
            "id": "id-2",
            "tipo": "texto",
            "n_tokens": 400,
            "tiene_tabla": True,
            "seccion": ["A", "B"],
        },
        {
            "id": "id-3",
            "tipo": "tabla",
            "n_tokens": 150,
            "tiene_tabla": True,
            "seccion": ["B"],
        },
    ]

    resumen = resumir(fragmentos, config)
    assert resumen["fragmentos"] == 3
    assert resumen["con_tabla"] == 2
    assert resumen["ids_repetidos"] == 0
    assert resumen["min"] == 200
    assert resumen["max"] == 400
    assert resumen["mediana"] == 300.0

    # Detección de IDs duplicados
    fragmentos_con_duplicados = fragmentos + [{"id": "id-1", "tipo": "texto", "n_tokens": 200, "tiene_tabla": False, "seccion": []}]
    resumen_dup = resumir(fragmentos_con_duplicados, config)
    assert resumen_dup["ids_repetidos"] == 1


def test_es_inicio_entrada_faq_en_espanol():
    def abre(texto):
        return es_inicio_entrada({"tipo": "parrafo", "texto": texto})

    # Preguntas: "P. " o "P: "
    assert abre("P. ¿Puede el Fuego propagarse a través de las paredes?") is True
    assert abre("P: ¿Puede el Fuego propagarse a través de las paredes?") is True

    # Errata: viñeta y página que se corrige
    assert abre("•\t Página 16, Fuego: La última frase de este epígrafe debería decir") is True

    # La respuesta no abre entrada: se queda en el fragmento de su pregunta
    assert abre("R. No, el Fuego no se puede propagar a través de las paredes.") is False

    # "Página N" en mitad de una frase tampoco
    assert abre("Los efectos descritos en la Página 16 no cambian.") is False
