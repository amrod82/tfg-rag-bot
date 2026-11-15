import json
import random
from types import SimpleNamespace

import pytest

import ingest.chunk as chunk
from ingest.chunk import (
    ChunkConfig, agrupar_bloques, cerrar, cola_solape, construir_fragmento,
    contar_tokens, leer_bloques, procesar_archivo,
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


def test_procesar_archivo_sin_version_se_salta(tmp_path, monkeypatch):
    monkeypatch.setattr(chunk, "cargar_config", lambda ruta: {})
    origen = tmp_path / "doc.jsonl"
    _escribir_bloques(origen, [reg(1, n=3)])
    assert procesar_archivo(origen, tmp_path / "fragmentos", CFG, TOK) is None
    assert not (tmp_path / "fragmentos").exists()
