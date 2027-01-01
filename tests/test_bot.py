"""
Pruebas unitarias para bot.bot: lista blanca, handlers de Telegram y arranque.

Los handlers son corrutinas; se ejecutan con asyncio.run para no depender de pytest-asyncio.
Telegram, Ollama y Qdrant se sustituyen por dobles: no hace falta red ni modelos.
"""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from ollama import ResponseError
from qdrant_client.http.exceptions import ResponseHandlingException
from telegram import Update
from telegram.constants import ChatAction

import bot.bot as bot

PREGUNTA = "¿Cómo funciona la carga de caballería?"


@pytest.fixture
def config():
    """Configuración mínima: solo los campos que lee el bot."""
    return SimpleNamespace(
        llm=SimpleNamespace(host="http://localhost:11434"),
        qdrant=SimpleNamespace(url="http://localhost:6333"),
        reranker=SimpleNamespace(activo=True),
    )


@pytest.fixture
def update():
    """Update de Telegram con usuario, chat y mensaje; las respuestas son AsyncMock."""
    u = MagicMock(spec=Update)
    u.effective_user = SimpleNamespace(id=123456, username="jugador_tow",
                                       first_name="Carlos", language_code="es")
    u.message = MagicMock()
    u.message.text = PREGUNTA
    u.message.reply_text = AsyncMock()
    u.message.chat.send_action = AsyncMock()
    u.effective_message = u.message
    return u


@pytest.fixture
def contexto():
    """Contexto de python-telegram-bot: error simulado y chat_data (memoria por chat)."""
    return SimpleNamespace(error=RuntimeError("Fallo simulado"), chat_data={})


@pytest.fixture
def registro():
    """Lo que devolvería rag.servicio.responder."""
    return {
        "pregunta": PREGUNTA,
        "resultado": {"respuesta": "La caballería carga con 2D6 + M.", "citas": []},
        "tiempos": {"total": 2.4, "rerank": 0.35, "llm": 1.8},
    }


@pytest.fixture
def rag(monkeypatch, config, registro):
    """Sustituye el RAG del bot y guarda las llamadas para comprobarlas."""
    llamadas = SimpleNamespace(responder=[], guardados=[], formateados=[],
                               salida="Respuesta formateada", error=None)

    def responder(pregunta, cfg, idioma):
        llamadas.responder.append((pregunta, cfg, idioma))
        if llamadas.error:
            raise llamadas.error
        return registro

    def formatear(resultado, max_texto_cita=None):
        llamadas.formateados.append((resultado, max_texto_cita))
        return llamadas.salida

    monkeypatch.setattr(bot, "cargar_config_rag", lambda: config)
    monkeypatch.setattr(bot, "responder", responder)
    monkeypatch.setattr(bot, "guardar_registro", llamadas.guardados.append)
    monkeypatch.setattr(bot, "formatear_salida", formatear)
    return llamadas


def texto_enviado(update) -> str:
    return update.message.reply_text.call_args.args[0]


def textos_enviados(update) -> list[str]:
    """Todos los mensajes enviados, en orden (/fuentes manda uno por cita)."""
    return [llamada.args[0] for llamada in update.message.reply_text.call_args_list]


# ids_permitidos

def test_ids_permitidos_vacio():
    assert bot.ids_permitidos("") == set()
    assert bot.ids_permitidos("  , ,   , ") == set()


def test_ids_permitidos_usuarios_y_grupos():
    assert bot.ids_permitidos("12345, -100987654321,  67890 ") == {12345, -100987654321, 67890}


def test_ids_permitidos_duplicados():
    assert bot.ids_permitidos("111, 111, 222") == {111, 222}


def test_ids_permitidos_ignora_invalidos_con_aviso(caplog):
    with caplog.at_level(logging.WARNING, logger="bot"):
        assert bot.ids_permitidos("123, abc, 45.6, @pepe, -999") == {123, -999}
    for invalido in ("abc", "45.6", "@pepe"):
        assert invalido in caplog.text


# start

@pytest.mark.parametrize("language_code, saludo, comando", [
    ("es", "Hola", "/ayuda"), (None, "Hola", "/ayuda"), ("fr", "Hola", "/ayuda"),
    ("en", "Hi", "/help"), ("en-GB", "Hi", "/help"),
])
def test_start_da_la_bienvenida_en_su_idioma(update, contexto, language_code, saludo, comando):
    update.effective_user.language_code = language_code
    asyncio.run(bot.start(update, contexto))

    texto = texto_enviado(update)
    assert texto.startswith(saludo)
    assert bot.corpus_activo().nombre in texto
    assert comando in texto


# ayuda

@pytest.mark.parametrize("language_code, titulo", [
    ("es", "Cómo usarme"), (None, "Cómo usarme"), ("en-US", "How to use me"),
])
def test_ayuda_en_su_idioma_con_ejemplo(update, contexto, language_code, titulo):
    update.effective_user.language_code = language_code
    asyncio.run(bot.ayuda(update, contexto))

    texto = texto_enviado(update)
    corpus = bot.corpus_activo()
    ejemplo = corpus.ejemplo_en if bot.es_ingles(language_code) else corpus.ejemplo_es
    assert texto.startswith(titulo)
    assert corpus.nombre in texto
    assert ejemplo and ejemplo in texto


def test_texto_ayuda_sin_ejemplo_no_deja_linea_vacia():
    texto = bot.texto_ayuda("es", "Juego", None)
    assert "Ejemplo" not in texto and "{" not in texto


# preguntar

def test_preguntar_flujo_completo(update, contexto, config, registro, rag):
    asyncio.run(bot.preguntar(update, contexto))

    update.message.chat.send_action.assert_awaited_once_with(ChatAction.TYPING)
    assert rag.responder == [(PREGUNTA, config, "es")]
    assert rag.guardados == [registro] and registro["canal"] == "telegram"
    assert rag.formateados == [(registro["resultado"], bot.MAX_TEXTO_CITA)]
    update.message.reply_text.assert_awaited_once_with("Respuesta formateada", do_quote=True)
    assert set(registro["bot"]["tiempos"]) == {"escribiendo", "responder", "envio"}
    assert registro["bot"]["recibido"] <= registro["bot"]["enviado"]


def test_preguntar_guarda_el_registro_aunque_falle_el_envio(update, contexto, registro, rag):
    update.message.reply_text.side_effect = RuntimeError("sin red")
    with pytest.raises(RuntimeError):
        asyncio.run(bot.preguntar(update, contexto))
    assert rag.guardados == [registro] and "envio" in registro["bot"]["tiempos"]


@pytest.mark.parametrize("language_code, idioma", [
    ("en", "en"), ("en-US", "en"), ("en-GB", "en"),
    ("es", "es"), ("fr", "es"), (None, "es"), ("", "es"),
])
def test_preguntar_idioma_del_usuario(update, contexto, rag, language_code, idioma):
    update.effective_user.language_code = language_code
    asyncio.run(bot.preguntar(update, contexto))
    assert rag.responder[0][2] == idioma


def test_preguntar_sin_username_registra_nombre_e_id(update, contexto, rag, caplog):
    update.effective_user.username = None
    update.effective_user.first_name = "Ana"
    update.effective_user.id = 98765

    with caplog.at_level(logging.INFO, logger="bot"):
        asyncio.run(bot.preguntar(update, contexto))
    assert "Ana (98765)" in caplog.text


def test_preguntar_ignora_mensaje_sin_texto_o_editado(update, contexto, rag):
    update.message = None
    asyncio.run(bot.preguntar(update, contexto))
    assert rag.responder == []

    update.message = MagicMock()
    update.message.text = None
    asyncio.run(bot.preguntar(update, contexto))
    assert rag.responder == []


def test_preguntar_recorta_al_limite_de_telegram(update, contexto, rag):
    rag.salida = "A" * (bot.LIMITE_TELEGRAM + 250)
    asyncio.run(bot.preguntar(update, contexto))

    texto = texto_enviado(update)
    assert len(texto) == bot.LIMITE_TELEGRAM
    assert texto == "A" * (bot.LIMITE_TELEGRAM - 1) + "…"


def test_preguntar_no_recorta_en_el_limite_exacto(update, contexto, rag):
    rag.salida = "B" * bot.LIMITE_TELEGRAM
    asyncio.run(bot.preguntar(update, contexto))
    assert texto_enviado(update) == rag.salida


@pytest.mark.parametrize("error, aviso, servicio", [
    (ConnectionError("Connection refused"),
     "El modelo de lenguaje no está disponible", "llm"),
    (ResponseError("model not found", status_code=404),
     "El modelo de lenguaje no está disponible", "llm"),
    (ResponseHandlingException(ConnectionError("Qdrant caído")),
     "La base de reglas no está disponible", "qdrant"),
])
def test_preguntar_servicio_caido(update, contexto, config, rag, caplog, error, aviso, servicio):
    rag.error = error
    with caplog.at_level(logging.ERROR, logger="bot"):
        asyncio.run(bot.preguntar(update, contexto))

    assert texto_enviado(update).startswith(aviso)
    assert rag.guardados == [] and rag.formateados == []
    direccion = config.llm.host if servicio == "llm" else config.qdrant.url
    assert direccion in caplog.text


def test_preguntar_guarda_las_citas_para_fuentes(update, contexto, registro, rag):
    cita = {"etiqueta": "F1", "documento": "Rulebook.pdf", "pagina_inicio": 200,
            "pagina_fin": 200, "seccion_txt": None, "texto": "Charge!"}
    registro["resultado"]["citas"] = [cita]
    asyncio.run(bot.preguntar(update, contexto))
    assert contexto.chat_data["ultimas_citas"] == [cita]


def test_preguntar_guarda_abstencion_como_lista_vacia(update, contexto, rag):
    asyncio.run(bot.preguntar(update, contexto))       # el registro de prueba no tiene citas
    assert contexto.chat_data["ultimas_citas"] == []


def test_preguntar_servicio_caido_no_toca_las_citas_anteriores(update, contexto, rag):
    contexto.chat_data["ultimas_citas"] = ["anteriores"]
    rag.error = ConnectionError("Connection refused")
    asyncio.run(bot.preguntar(update, contexto))
    assert contexto.chat_data["ultimas_citas"] == ["anteriores"]


# recortar

def test_recortar_deja_igual_lo_que_cabe():
    assert bot.recortar("abc", 3) == "abc"


def test_recortar_corta_con_puntos_suspensivos():
    assert bot.recortar("abcdef", 4) == "abc…"
    assert len(bot.recortar("x" * (bot.LIMITE_TELEGRAM + 1))) == bot.LIMITE_TELEGRAM


# fuentes

def cita(etiqueta="F1", texto="Chargers move first.", **campos):
    return {"etiqueta": etiqueta, "id": f"id-{etiqueta}", "documento": "Rulebook.pdf",
            "pagina_inicio": 200, "pagina_fin": 200, "seccion_txt": "CHARGES", "texto": texto, **campos}


@pytest.mark.parametrize("language_code, esperado", [
    ("es", bot.FUENTES_SIN_RESPUESTA_ES), (None, bot.FUENTES_SIN_RESPUESTA_ES),
    ("en-US", bot.FUENTES_SIN_RESPUESTA_EN),
])
def test_fuentes_sin_pregunta_previa(update, contexto, language_code, esperado):
    update.effective_user.language_code = language_code
    asyncio.run(bot.fuentes(update, contexto))
    assert textos_enviados(update) == [esperado]


@pytest.mark.parametrize("language_code, esperado", [
    ("es", bot.FUENTES_ABSTENCION_ES), ("en", bot.FUENTES_ABSTENCION_EN),
])
def test_fuentes_tras_una_abstencion(update, contexto, language_code, esperado):
    update.effective_user.language_code = language_code
    contexto.chat_data["ultimas_citas"] = []
    asyncio.run(bot.fuentes(update, contexto))
    assert textos_enviados(update) == [esperado]


@pytest.mark.parametrize("language_code, cabecera", [
    ("es", bot.FUENTES_CABECERA_ES), ("en", bot.FUENTES_CABECERA_EN),
])
def test_fuentes_muestra_las_citas_de_la_ultima_respuesta(update, contexto, language_code, cabecera):
    update.effective_user.language_code = language_code
    contexto.chat_data["ultimas_citas"] = [cita("F1"), cita("F3", pagina_inicio=12, pagina_fin=13)]
    asyncio.run(bot.fuentes(update, contexto))

    cabecera_enviada, f1, f3 = textos_enviados(update)
    assert cabecera_enviada == cabecera
    assert f1 == "[F1] Rulebook, p. 200 · CHARGES · Chargers move first."
    assert f3.startswith("[F3] Rulebook, p. 12–13")


def test_fuentes_tras_preguntar(update, contexto, registro, rag):
    registro["resultado"]["citas"] = [cita("F2")]
    asyncio.run(bot.preguntar(update, contexto))
    asyncio.run(bot.fuentes(update, contexto))
    assert textos_enviados(update)[-1].startswith("[F2] Rulebook")


def test_mensajes_fuentes_recorta_cada_extracto(monkeypatch):
    # Límite pequeño para que lo note el extracto y no el límite de Telegram del mensaje
    monkeypatch.setattr(bot, "MAX_EXTRACTO_FUENTES", 50)
    _, f1, f2 = bot.mensajes_fuentes([cita("F1", texto="x" * 80), cita("F2", texto="z" * 30)], "es")
    assert f1.endswith("x" * 50 + "…") and "x" * 51 not in f1
    assert f2.endswith("z" * 30)


def test_mensajes_fuentes_una_cita_por_mensaje_dentro_del_limite():
    muchas = [cita(f"F{i}", texto="y" * (bot.LIMITE_TELEGRAM + 100)) for i in range(1, 15)]
    mensajes = bot.mensajes_fuentes(muchas, "es")
    assert len(mensajes) == 1 + 14                       # cabecera + todas las citas, ninguna se pierde
    assert all(len(m) <= bot.LIMITE_TELEGRAM for m in mensajes)
    assert mensajes[1].startswith("[F1]") and mensajes[-1].startswith("[F14]")


# manejar_error

def test_manejar_error_avisa_al_usuario(update, contexto, caplog):
    with caplog.at_level(logging.ERROR, logger="bot"):
        asyncio.run(bot.manejar_error(update, contexto))

    update.effective_message.reply_text.assert_awaited_once_with(
        "Ha ocurrido un error inesperado. Ya está registrado.")
    assert "Error no controlado" in caplog.text


@pytest.mark.parametrize("update_invalido", [None, "no-es-un-update"])
def test_manejar_error_sin_update(contexto, caplog, update_invalido):
    with caplog.at_level(logging.ERROR, logger="bot"):
        asyncio.run(bot.manejar_error(update_invalido, contexto))
    assert "Error no controlado" in caplog.text


def test_manejar_error_sin_mensaje(contexto):
    sin_mensaje = MagicMock(spec=Update)
    sin_mensaje.effective_message = None
    asyncio.run(bot.manejar_error(sin_mensaje, contexto))      # no debe lanzar


# main

@pytest.fixture
def arranque(monkeypatch, config):
    """Prepara main() sin Telegram ni modelos; devuelve la app falsa y los cargadores."""
    app = MagicMock()
    builder = MagicMock()
    builder.token.return_value = builder
    builder.build.return_value = app
    cargadores = SimpleNamespace(modelo=MagicMock(), reranker=MagicMock())

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "token-falso")
    monkeypatch.setattr(bot, "cargar_config_rag", lambda: config)
    monkeypatch.setattr(bot, "cargar_modelo", cargadores.modelo)
    monkeypatch.setattr(bot, "cargar_reranker", cargadores.reranker)
    monkeypatch.setattr(bot, "ApplicationBuilder", lambda: builder)
    return SimpleNamespace(app=app, builder=builder, **vars(cargadores))


def permitir(monkeypatch, usuarios: str, grupos: str) -> None:
    monkeypatch.setenv("TELEGRAM_USUARIOS_PERMITIDOS", usuarios)
    monkeypatch.setenv("TELEGRAM_GRUPOS_PERMITIDOS", grupos)


def test_main_arranca_con_reranker(monkeypatch, config, arranque):
    permitir(monkeypatch, "111,222", "-100333")
    bot.main()

    arranque.modelo.assert_called_once_with(config)
    arranque.reranker.assert_called_once_with(config)
    arranque.builder.token.assert_called_once_with("token-falso")
    assert arranque.app.add_handler.call_count == 4    # start, ayuda/help, fuentes/sources y preguntas
    arranque.app.add_error_handler.assert_called_once_with(bot.manejar_error)
    arranque.app.run_polling.assert_called_once_with()


def test_main_registra_los_comandos(monkeypatch, arranque):
    permitir(monkeypatch, "111", "")
    bot.main()

    comandos = {}
    for llamada in arranque.app.add_handler.call_args_list:
        handler = llamada.args[0]
        for comando in getattr(handler, "commands", ()):
            comandos[comando] = handler.callback
    assert comandos == {"start": bot.start, "ayuda": bot.ayuda, "help": bot.ayuda,
                        "fuentes": bot.fuentes, "sources": bot.fuentes}


def test_main_sin_reranker_no_lo_carga(monkeypatch, config, arranque):
    permitir(monkeypatch, "111", "")
    config.reranker.activo = False
    bot.main()
    arranque.reranker.assert_not_called()


def test_main_avisa_si_nadie_tiene_acceso(monkeypatch, arranque, caplog):
    permitir(monkeypatch, "", "")
    with caplog.at_level(logging.WARNING, logger="bot"):
        bot.main()
    assert "No hay usuarios ni grupos permitidos" in caplog.text


def test_main_falla_sin_token(monkeypatch, arranque):
    permitir(monkeypatch, "111", "")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    with pytest.raises(KeyError, match="TELEGRAM_BOT_TOKEN"):
        bot.main()
