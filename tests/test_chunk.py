import json
import random
from types import SimpleNamespace

import pytest

import ingest.chunk as chunk
from ingest.chunk import (
    ChunkConfig, agrupar_bloques, agrupar_entradas, cerrar, cola_solape, construir_fragmento,
    contar_tokens, es_inicio_entrada, leer_bloques, procesar_archivo, quitar_textos,
)


# --- Utilidades de las pruebas ----------------------------------------------

class TokenizadorFalso:
    """Imita la parte de tokenizers.Tokenizer que usa chunk.py: un token por palabra."""

    def encode(self, texto, add_special_tokens=True):
        return SimpleNamespace(ids=texto.split())

    def encode_batch(self, textos, add_special_tokens=True):
        return [self.encode(t) for t in textos]


TOK = TokenizadorFalso()
CFG = ChunkConfig(maximo=10, solape=3, nivel_corte=1)


def reg(orden, tipo="parrafo", n=1, ruta=("A",), nivel=None, pagina=1):
    """Registro de bloques mínimo, con n_tokens ya puesto."""
    return {
        "pdf": "doc.pdf", "orden": orden, "tipo": tipo, "nivel": nivel,
        "texto": " ".join([f"p{orden}"] * n), "n_tokens": n, "ruta": list(ruta),
        "pagina_pdf": pagina + 2, "pagina_impresa": pagina,
    }


def ordenes(grupos):
    """Grupos como listas de (orden, es_solape), para comparar a ojo."""
    return [[(r["orden"], bool(r.get("solape"))) for r in g] for g in grupos]


def treg(orden, texto, tipo="parrafo", ruta=("FAQ",), nivel=None):
    """Registro con un texto dado; un token por palabra, como TokenizadorFalso."""
    return {**reg(orden, tipo, ruta=ruta, nivel=nivel), "texto": texto, "n_tokens": len(texto.split())}


def orden_grupos(grupos):
    return [[r["orden"] for r in g] for g in grupos]


# --- Lectura y recuento -----------------------------------------------------

def test_leer_bloques_ordena_e_ignora_lineas_vacias(tmp_path):
    ruta = tmp_path / "doc.jsonl"
    ruta.write_text(json.dumps(reg(2)) + "\n\n" + json.dumps(reg(1)) + "\n", encoding="utf-8")
    assert [r["orden"] for r in leer_bloques(ruta)] == [1, 2]


def test_contar_tokens():
    registros = [{"texto": "uno dos tres"}, {"texto": "uno"}]
    assert [r["n_tokens"] for r in contar_tokens(registros, TOK)] == [3, 1]


def test_contar_tokens_lista_vacia():
    assert contar_tokens([], TOK) == []


# --- cerrar y cola_solape ---------------------------------------------------

def test_cerrar_no_emite_grupo_solo_de_solape():
    grupos = []
    cerrar(grupos, [{**reg(1), "solape": True}], nuevos=0)
    assert grupos == []


def test_cerrar_no_emite_grupo_solo_de_subtitulos():
    grupos = []
    cerrar(grupos, [reg(1, "encabezado", nivel=2)], nuevos=1)
    assert grupos == []


def test_cola_solape_toma_parrafos_del_final_marcados():
    grupo = [reg(1, n=2), reg(2, n=2), reg(3, n=2)]
    cola = cola_solape(grupo, 3)
    assert [(r["orden"], r["solape"]) for r in cola] == [(2, True), (3, True)]
    assert "solape" not in grupo[2]          # copias, no modifica el original


def test_cola_solape_se_corta_en_una_tabla():
    assert cola_solape([reg(1, n=2), reg(2, "tabla", n=2)], 3) == []


def test_cola_solape_vacia_si_el_ultimo_es_muy_largo():
    assert cola_solape([reg(1, n=7)], 3) == []


# --- agrupar_bloques ---------------------------------------------------------

def test_encabezado_de_nivel_de_corte_cierra_sin_solape():
    rs = [reg(0, "encabezado", ruta=["A"], nivel=1), reg(1, n=4, ruta=["A"]),
          reg(2, "encabezado", ruta=["B"], nivel=1), reg(3, n=4, ruta=["B"])]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False)], [(3, False)]]


def test_subtitulo_profundo_queda_dentro_del_texto():
    rs = [reg(1, n=3, ruta=["A"]), reg(2, "encabezado", n=1, ruta=["A", "B"], nivel=2),
          reg(3, n=3, ruta=["A", "B"])]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False), (2, False), (3, False)]]


def test_tabla_que_cabe_va_con_su_texto():
    rs = [reg(1, n=3), reg(2, "tabla", n=4), reg(3, n=2)]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False), (2, False), (3, False)]]


def test_tabla_demasiado_grande_va_sola():
    rs = [reg(1, n=3), reg(2, "tabla", n=20), reg(3, n=2)]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False)], [(2, False)], [(3, False)]]


def test_citas_y_capitulares_fuera():
    rs = [reg(1, n=2), reg(2, "cita", n=2), reg(3, "capitular", n=1), reg(4, n=2)]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False), (4, False)]]


def test_solape_al_pasar_del_maximo():
    rs = [reg(1, n=4), reg(2, n=3), reg(3, n=5)]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False), (2, False)], [(2, True), (3, False)]]


def test_sin_fragmento_duplicado_de_solo_solape():
    rs = [reg(1, n=4), reg(2, n=3), reg(3, n=9)]
    grupos = agrupar_bloques(rs, CFG)
    assert ordenes(grupos) == [[(1, False), (2, False)], [(3, False)]]


def test_subtitulo_no_queda_huerfano_al_final():
    rs = [reg(1, n=7, ruta=["A"]), reg(2, "encabezado", n=1, ruta=["A", "B"], nivel=2),
          reg(3, n=5, ruta=["A", "B"])]
    grupos = agrupar_bloques(rs, CFG)
    assert grupos[0][-1]["tipo"] != "encabezado"
    assert ordenes(grupos) == [[(1, False)], [(2, False), (3, False)]]


def test_subseccion_vacia_no_deja_subtitulo_al_final():
    rs = [reg(1, n=3, ruta=["A"]), reg(2, "encabezado", n=1, ruta=["A", "B"], nivel=2),
          reg(3, "encabezado", ruta=["C"], nivel=1), reg(4, n=2, ruta=["C"])]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False)], [(4, False)]]


def test_parrafo_mayor_que_el_maximo_va_solo():
    rs = [reg(1, n=15), reg(2, n=2)]
    assert ordenes(agrupar_bloques(rs, CFG)) == [[(1, False)], [(2, False)]]


def test_propiedades_con_registros_aleatorios():
    """Ningún grupo pasa del máximo, ni cruza secciones, y todo el contenido aparece."""
    rnd = random.Random(42)
    rs, orden = [], 0
    for seccion in ["A", "B", "C"]:
        rs.append(reg(orden, "encabezado", ruta=[seccion], nivel=1)); orden += 1
        for sub in ["x", "y"]:
            rs.append(reg(orden, "encabezado", ruta=[seccion, sub], nivel=2)); orden += 1
            for _ in range(rnd.randint(1, 6)):
                tipo = rnd.choice(["parrafo", "parrafo", "parrafo", "tabla", "cita"])
                rs.append(reg(orden, tipo, n=rnd.randint(1, 6), ruta=[seccion, sub])); orden += 1

    grupos = agrupar_bloques(rs, CFG)
    for g in grupos:
        assert sum(r["n_tokens"] for r in g) <= CFG.maximo
        assert len({r["ruta"][0] for r in g}) == 1
        assert any(not r.get("solape") and r["tipo"] != "encabezado" for r in g)
    contenido = {r["orden"] for r in rs if r["tipo"] in ("parrafo", "tabla")}
    agrupado = {r["orden"] for g in grupos for r in g if not r.get("solape")}
    assert contenido <= agrupado


# --- agrupar_entradas (FAQ) ------------------------------------------------------

CFG_FAQ = ChunkConfig(maximo=40, solape=3, nivel_corte=1)


@pytest.mark.parametrize("texto", [
    "Q: Can a missile weapon be used in combat? A: No.",
    "*Fire & Flee: Change the first paragraph of the rule as follows: ‘If the majority…’",
    "Swiftstride: Change the rule as follows: ‘A unit which consists entirely…’",
    "*Unstable: Add the following to the end of the first paragraph: ‘These…’",
    "Miners: Reduce the cost of blasting charges to ‘+1 point per model’.",
    "Badlands Ogre Bulls*: Under ‘Options’, change the cost of upgrading one model.",
])
def test_es_inicio_entrada(texto):
    assert es_inicio_entrada(treg(1, texto))


@pytest.mark.parametrize("texto", [
    "A: Yes. Whilst unit champions are not characters, they function like characters.",
    "Note that when a unit wheels, those at its rear do not really follow a long curve.",
    "• Cannot move (except to flee). • Cannot shoot or cast spells.",
    "‘Massed Infantry: See Regular Infantry entry, above.’",
    "Designers’ Note: Errata marked with an asterisk (*) have been corrected.",
    "Special Rules: Close Order, Horde, Mark of Chaos Undivided, Shieldwall, Warband",
])
def test_no_es_inicio_entrada(texto):
    assert not es_inicio_entrada(treg(1, texto))


def test_tabla_abre_entrada_si_empieza_por_una_correccion():
    texto = "Pages 212 & 214\n*Flail: Change the weapon profile as follows:\n | R | S | AP"
    assert es_inicio_entrada(treg(1, texto, tipo="tabla"))


@pytest.mark.parametrize("texto", [
    "Q: x A: y",                                           # las preguntas no van en tablas
    "Troop Type: | Regular infantry\nBase Size: | 30 x 30 mm",
    "Options:\nThe entire unit may take one of the following:",
])
def test_tabla_normal_no_abre_entrada(texto):
    assert not es_inicio_entrada(treg(1, texto, tipo="tabla"))


def test_una_entrada_por_pregunta_y_las_notas_con_la_suya():
    rs = [treg(0, "Frequently Asked Questions", "encabezado", nivel=2),
          treg(1, "Q: Uno? A: Sí."), treg(2, "Q: Dos? A: No."),
          treg(3, "Note that this also applies to dos."),
          treg(4, "Magic", "encabezado", ruta=("FAQ", "Magic"), nivel=3),
          treg(5, "Q: Tres? A: No.", ruta=("FAQ", "Magic"))]

    assert orden_grupos(agrupar_entradas(rs, CFG_FAQ)) == [[1], [2, 3], [5]]


def test_pregunta_partida_en_dos_parrafos_va_junta():
    rs = [treg(1, "Q: Impact Hits cannot be directed against a character?"),
          treg(2, "A: Yes. Whilst unit champions are not characters…")]

    assert orden_grupos(agrupar_entradas(rs, CFG_FAQ)) == [[1, 2]]


def test_correccion_con_vinetas_y_texto_citado():
    rs = [treg(0, "Page 178", "encabezado", ruta=("Errata", "Page 178"), nivel=3),
          treg(1, "*Stupidity: Change the first paragraph as follows:", ruta=("Errata", "Page 178")),
          treg(2, "• Cannot move (except to flee).", ruta=("Errata", "Page 178")),
          treg(3, "Swiftstride: Change the rule as follows: ‘A unit…’", ruta=("Errata", "Page 178"))]

    assert orden_grupos(agrupar_entradas(rs, CFG_FAQ)) == [[1, 2], [3]]


def test_un_encabezado_abre_bloque_aunque_no_haya_pregunta():
    # Página que actualiza el perfil de una unidad: texto, tablas y reglas especiales.
    ruta = ("Chaos Marauders",)
    rs = [treg(0, "Chaos Marauders", "encabezado", ruta=ruta, nivel=1),
          treg(1, "This page updates the profile for Chaos Marauders.", ruta=ruta),
          treg(2, "| M | WS | BS", "tabla", ruta=ruta),
          treg(3, "Special Rules: Close Order, Horde", ruta=ruta),
          treg(4, "Marauder Horsemen", "encabezado", ruta=("Marauder Horsemen",), nivel=1),
          treg(5, "This page updates the profile for Marauder Horsemen.", ruta=("Marauder Horsemen",))]

    assert orden_grupos(agrupar_entradas(rs, CFG_FAQ)) == [[1, 2, 3], [5]]


def test_entrada_mayor_que_el_maximo_se_parte():
    rs = [treg(1, "Q: " + "larga " * 30 + "A: No."), treg(2, "Note " * 30)]

    grupos = agrupar_entradas(rs, CFG_FAQ)

    assert orden_grupos(grupos) == [[1], [2]]
    assert all(sum(r["n_tokens"] for r in g) <= CFG_FAQ.maximo for g in grupos)


def test_entradas_sin_citas_ni_secciones_fuera():
    rs = [treg(1, "Q: Uno? A: Sí."), treg(2, "“Una cita”", "cita"),
          treg(3, "Q: Fuera? A: No.", ruta=("Fuera",))]

    assert orden_grupos(agrupar_entradas(rs, CFG_FAQ, ["Fuera"])) == [[1]]


def test_quitar_textos_por_prefijo():
    rs = [treg(1, "This document collects amendments…"), treg(2, "Q: Uno? A: Sí.")]

    assert orden_grupos([quitar_textos(rs, ["This document collects"])]) == [[2]]
    assert quitar_textos(rs, []) is rs


# --- construir_fragmento -----------------------------------------------------

def test_fragmento_seccion_es_prefijo_comun_y_lleva_metadatos():
    grupo = [reg(1, n=2, ruta=["A", "B"], pagina=10), reg(2, "tabla", n=2, ruta=["A", "C"], pagina=11)]
    f = construir_fragmento(grupo, {"version": "1.0"}, TOK)
    assert f["seccion"] == ["A"]
    assert f["texto_embed"].startswith("A\n\n")
    assert (f["tipo"], f["tiene_tabla"]) == ("texto", True)
    assert (f["pagina_inicio"], f["pagina_fin"], f["orden_inicio"], f["orden_fin"]) == (10, 11, 1, 2)
    assert (f["documento"], f["version"]) == ("doc.pdf", "1.0")


def test_fragmento_de_una_sola_regla_conserva_la_ruta_completa():
    f = construir_fragmento([reg(1, n=2, ruta=["A", "B"])], {"version": "1.0"}, TOK)
    assert f["seccion_txt"] == "A > B"


def test_fragmento_sin_seccion_no_empieza_con_salto():
    f = construir_fragmento([reg(1, n=2, ruta=[])], {"version": "1.0"}, TOK)
    assert f["texto_embed"] == f["texto"]


def test_fragmento_lleva_el_tipo_de_documento_de_la_configuracion():
    grupo = [reg(1, n=2)]
    assert construir_fragmento(grupo, {"version": "1.0", "tipo_documento": "faq"}, TOK)["tipo_documento"] == "faq"
    assert construir_fragmento(grupo, {"version": "1.0"}, TOK)["tipo_documento"] is None


def test_tipo_tabla_solo_si_es_una_tabla_sola():
    f = construir_fragmento([reg(1, "tabla", n=20)], {"version": "1.0"}, TOK)
    assert f["tipo"] == "tabla"


def test_id_estable_y_sensible_a_version_y_texto():
    grupo = [reg(1, n=2)]
    a = construir_fragmento(grupo, {"version": "1.0"}, TOK)["id"]
    assert a == construir_fragmento(grupo, {"version": "1.0"}, TOK)["id"]
    assert a != construir_fragmento(grupo, {"version": "1.1"}, TOK)["id"]
    assert a != construir_fragmento([reg(1, n=3)], {"version": "1.0"}, TOK)["id"]


# --- procesar_archivo ---------------------------------------------------------

def _escribir_bloques(ruta, registros):
    ruta.write_text("".join(json.dumps(r) + "\n" for r in registros), encoding="utf-8")


def test_procesar_archivo_escribe_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(chunk, "cargar_config", lambda ruta: {"version": "1.0"})
    origen = tmp_path / "doc.jsonl"
    _escribir_bloques(origen, [reg(0, "encabezado", ruta=["A"], nivel=1), reg(1, n=3)])

    resumen = procesar_archivo(origen, tmp_path / "fragmentos", CFG, TOK)

    lineas = (tmp_path / "fragmentos" / "doc.jsonl").read_text(encoding="utf-8").splitlines()
    assert resumen["fragmentos"] == len(lineas) == 1
    assert json.loads(lineas[0])["version"] == "1.0"


def test_procesar_archivo_por_entrada(tmp_path, monkeypatch):
    config = {"version": "1.5.3", "tipo_documento": "faq", "fragmentacion": "entrada",
              "textos_fuera": ["This document collects"]}
    monkeypatch.setattr(chunk, "cargar_config", lambda ruta: config)
    origen = tmp_path / "doc.jsonl"
    _escribir_bloques(origen, [treg(0, "This document collects amendments to the rules."),
                               treg(1, "Q: Uno? A: Sí."), treg(2, "Q: Dos? A: No.")])

    procesar_archivo(origen, tmp_path / "fragmentos", CFG, TOK)

    lineas = (tmp_path / "fragmentos" / "doc.jsonl").read_text(encoding="utf-8").splitlines()
    fragmentos = [json.loads(linea) for linea in lineas]
    assert [f["texto"] for f in fragmentos] == ["Q: Uno? A: Sí.", "Q: Dos? A: No."]
    assert {f["tipo_documento"] for f in fragmentos} == {"faq"}


def test_procesar_archivo_fragmentacion_desconocida_se_salta(tmp_path, monkeypatch):
    monkeypatch.setattr(chunk, "cargar_config", lambda ruta: {"version": "1.0", "fragmentacion": "otra"})
    origen = tmp_path / "doc.jsonl"
    _escribir_bloques(origen, [reg(1, n=3)])
    assert procesar_archivo(origen, tmp_path / "fragmentos", CFG, TOK) is None


def test_procesar_archivo_sin_version_se_salta(tmp_path, monkeypatch):
    monkeypatch.setattr(chunk, "cargar_config", lambda ruta: {})
    origen = tmp_path / "doc.jsonl"
    _escribir_bloques(origen, [reg(1, n=3)])
    assert procesar_archivo(origen, tmp_path / "fragmentos", CFG, TOK) is None
    assert not (tmp_path / "fragmentos").exists()
