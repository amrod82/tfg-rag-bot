"""
Bot de Telegram: recibe preguntas de reglas y responde con el RAG.

Uso: python -m bot.bot   (necesita TELEGRAM_BOT_TOKEN en .env)
"""
import asyncio
import logging
import os
import time

from dotenv import load_dotenv
from ollama import ResponseError
from qdrant_client.http.exceptions import ResponseHandlingException
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from embeddings.config import cargar_config_rag
from ingest.utils import configurar_logging
from rag.formato import formatear_salida
from rag.servicio import guardar_registro, responder, etapa
from rag.recuperacion import cargar_modelo, cargar_reranker
from ingest.corpus import corpus_activo
from rag.formato import formatear_cita

load_dotenv()
configurar_logging()
logger = logging.getLogger("bot")

LIMITE_TELEGRAM = 4096      # caracteres por mensaje
MAX_TEXTO_CITA = 200        # caracteres del fragmento citado en cada fuente


TEXTO_START_ES = (
    "Hola, soy un asistente de reglas de {juego}. Escríbeme tu duda y te "
    "responderé citando la página donde está la regla.\n"
    "Escribe /ayuda para ver cómo usarme."
)
TEXTO_START_EN = (
    "Hi, I'm a rules assistant for {juego}. Send me your question and I'll "
    "answer citing the page where the rule is.\n"
    "Type /help to see how to use me."
)

TEXTO_AYUDA_ES = (
    "Cómo usarme\n\n"
    "• Escribe tu pregunta de reglas de {juego} en un solo mensaje, en español o en inglés.\n"
    "{linea_ejemplo}"
    "• Respondo solo con lo que dicen los documentos oficiales (reglamento, suplementos y FAQ) "
    "y cito la página de cada dato.\n"
    "• Si no encuentro la respuesta en esos documentos, te lo digo en lugar de inventarla. "
    "Prueba a reformular con el nombre exacto de la regla.\n"
    "• Soy un asistente experimental: ante una duda importante en partida, comprueba la página citada.\n\n"
    "Comandos\n"
    "/ayuda: muestra este mensaje"
    "/fuentes: muestra los fragmentos usados en mi última respuesta"
)
TEXTO_AYUDA_EN = (
    "How to use me\n\n"
    "• Send your {juego} rules question in a single message, in English or Spanish.\n"
    "{linea_ejemplo}"
    "• I only answer from the official documents (rulebook, supplements and FAQ) "
    "and cite the page for each point.\n"
    "• If I can't find the answer in those documents, I'll say so instead of making it up. "
    "Try rephrasing with the exact rule name.\n"
    "• I'm an experimental assistant: for important rulings during a game, check the cited page.\n\n"
    "Commands\n"
    "/help: shows this message"
    "/sources: shows the passages used in my last answer"
)
LINEA_EJEMPLO_ES = "  Ejemplo: {ejemplo}\n"
LINEA_EJEMPLO_EN = "  Example: {ejemplo}\n"


MAX_EXTRACTO_FUENTES = 4096   

FUENTES_SIN_RESPUESTA_ES = "Todavía no he respondido ninguna pregunta en este chat."
FUENTES_SIN_RESPUESTA_EN = "I haven't answered any question in this chat yet."
FUENTES_ABSTENCION_ES = "Mi última respuesta no se basó en ningún fragmento porque no encontré la información."
FUENTES_ABSTENCION_EN = "My last answer wasn't based on any passage because I couldn't find the information."
FUENTES_CABECERA_ES = "Fragmentos usados en mi última respuesta:"
FUENTES_CABECERA_EN = "Passages used in my last answer:"


def es_ingles(language_code: str | None) -> bool:
    """True si el cliente de Telegram del usuario está en inglés."""
    return (language_code or "").lower().startswith("en")


def texto_start(language_code: str | None, juego: str) -> str:
    plantilla = TEXTO_START_EN if es_ingles(language_code) else TEXTO_START_ES
    return plantilla.format(juego=juego)


def texto_ayuda(language_code: str | None, juego: str, ejemplo: str | None = None) -> str:
    ingles = es_ingles(language_code)
    plantilla = TEXTO_AYUDA_EN if ingles else TEXTO_AYUDA_ES
    linea = ""
    if ejemplo:
        linea = (LINEA_EJEMPLO_EN if ingles else LINEA_EJEMPLO_ES).format(ejemplo=ejemplo)
    return plantilla.format(juego=juego, linea_ejemplo=linea)


def ids_permitidos(white_list: str) -> set[int]:
    """Devuelve los IDs de usuarios y grupos permitidos a usar el bot."""
    ids = set()
    for s in white_list.split(","):
        s = s.strip()
        if not s:
            continue
        try:
            ids.add(int(s))
        except ValueError:
            logger.warning("Se ignora %r por no ser un ID de Telegram válido.", s)
    return ids


def recortar(texto: str, limite: int = LIMITE_TELEGRAM) -> str:
    """Corta el texto al límite de Telegram, terminando en '…' si sobra."""
    if len(texto) <= limite:
        return texto
    return texto[:limite - 1] + "…"


def texto_fuentes(citas: list | None, language_code: str | None) -> str:
    ingles = es_ingles(language_code)
    if citas is None:
        return FUENTES_SIN_RESPUESTA_EN if ingles else FUENTES_SIN_RESPUESTA_ES
    if not citas:
        return FUENTES_ABSTENCION_EN if ingles else FUENTES_ABSTENCION_ES
    cabecera = FUENTES_CABECERA_EN if ingles else FUENTES_CABECERA_ES
    bloques = [formatear_cita(c, max_texto=MAX_EXTRACTO_FUENTES) for c in citas]
    return recortar("\n\n".join([cabecera] + bloques))


def mensajes_fuentes(citas: list | None, language_code: str | None) -> list[str]:
    ingles = es_ingles(language_code)
    if citas is None:
        return [FUENTES_SIN_RESPUESTA_EN if ingles else FUENTES_SIN_RESPUESTA_ES]
    if not citas:
        return [FUENTES_ABSTENCION_EN if ingles else FUENTES_ABSTENCION_ES]
    cabecera = FUENTES_CABECERA_EN if ingles else FUENTES_CABECERA_ES
    return [cabecera] + [recortar(formatear_cita(c, max_texto=MAX_EXTRACTO_FUENTES)) for c in citas]


async def ayuda(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    u = update.effective_user    
    logger.info("Ayuda pedida por %s", u.language_code)
    corpus = corpus_activo()
    ejemplo = corpus.ejemplo_en if es_ingles(u.language_code) else corpus.ejemplo_es
    await update.message.reply_text(texto_ayuda(u.language_code, corpus.nombre, ejemplo))


async def fuentes(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    u = update.effective_user
    logger.info("Fuentes pedidas por %s", u.language_code)
    for mensaje in mensajes_fuentes(context.chat_data.get("ultimas_citas"), u.language_code):
        await update.message.reply_text(mensaje)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    u = update.effective_user
    logger.info("Start pedido por %s", u.language_code)
    await update.message.reply_text(texto_start(u.language_code, corpus_activo().nombre))


async def preguntar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Responde a un mensaje de texto con el RAG y guarda el registro de la consulta."""
    if update.message is None or not update.message.text:
        return

    recibido = time.time()
    tiempos_bot: dict[str, float] = {}

    config = cargar_config_rag()
    pregunta = update.message.text

    u = update.effective_user
    usuario = f"@{u.username}" if u.username else f"{u.first_name} ({u.id})"
    logger.info("Pregunta de %s: %s", usuario, pregunta)
    idioma = "en" if es_ingles(u.language_code) else "es"

    with etapa(tiempos_bot, "escribiendo"):
        await update.message.chat.send_action(ChatAction.TYPING)

    # responder() es síncrono y tarda segundos: en un hilo, para no bloquear el bucle del bot.
    try:
        with etapa(tiempos_bot, "responder"):
            mensaje = await asyncio.to_thread(responder, pregunta, config, idioma)
    except (ConnectionError, ResponseError) as e:       # Ollama caído, túnel cerrado o modelo no descargado
        logger.error("Ollama no responde en %s: %s", config.llm.host, e)
        await update.message.reply_text("El modelo de lenguaje no está disponible ahora mismo. Inténtalo en unos minutos.")
        return
    except ResponseHandlingException as e:              # Qdrant caído
        logger.error("Qdrant no responde en %s: %s", config.qdrant.url, e)
        await update.message.reply_text("La base de reglas no está disponible ahora mismo. Inténtalo en unos minutos.")
        return

    t = mensaje["tiempos"]
    logger.info("Respondida en %.1f s (rerank %.2f s, LLM %.1f s)",
                t["total"], t.get("rerank", 0), t.get("llm", 0))
    mensaje["canal"] = "telegram"

    context.chat_data["ultimas_citas"] = mensaje["resultado"]["citas"]

    texto = recortar(formatear_salida(mensaje["resultado"], max_texto_cita=MAX_TEXTO_CITA))

    try:
        with etapa(tiempos_bot, "envio"):
            await update.message.reply_text(texto, do_quote=True)
    finally:
        mensaje["bot"] = {"recibido": round(recibido, 3),
                        "enviado": round(time.time(), 3),
                        "tiempos": tiempos_bot}
        guardar_registro(mensaje)


async def manejar_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Último recurso: registra el error y avisa al usuario si es posible."""
    logger.error("Error no controlado", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text("Ha ocurrido un error inesperado. Ya está registrado.")


def main() -> None:
    # Los IDs de usuarios y grupos permitidos a usar el bot, según .env
    usuarios = ids_permitidos(os.getenv("TELEGRAM_USUARIOS_PERMITIDOS", ""))
    grupos = ids_permitidos(os.getenv("TELEGRAM_GRUPOS_PERMITIDOS", ""))
    if not usuarios and not grupos:
        logger.warning("No hay usuarios ni grupos permitidos: el bot no responderá a nadie.")
    else:
        logger.info("Acceso permitido a %d usuarios y %d grupos", len(usuarios), len(grupos))

    # Configuramos los filtros de acceso
    acceso = filters.User(user_id=usuarios) | filters.Chat(chat_id=grupos)
    
    # Los modelos se cargan antes de aceptar mensajes: así no los paga el primer usuario.
    config = cargar_config_rag()
    logger.info("Cargando modelos...")
    cargar_modelo(config)
    if config.reranker.activo:
        cargar_reranker(config)
    logger.info("Modelos cargados")

    app = ApplicationBuilder().token(os.environ["TELEGRAM_BOT_TOKEN"]).build()
    app.add_handler(CommandHandler("start", start, filters=acceso))
    app.add_handler(CommandHandler(["ayuda", "help"], ayuda, filters=acceso))
    app.add_handler(CommandHandler(["fuentes", "sources"], fuentes, filters=acceso))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND & ~filters.UpdateType.EDITED_MESSAGE & acceso, preguntar))
    app.add_error_handler(manejar_error)

    logger.info("Bot en ejecución")
    app.run_polling()


if __name__ == "__main__":
    main()
