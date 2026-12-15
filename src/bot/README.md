# bot

Interfaz de Telegram del asistente. No tiene lógica de RAG propia: usa `rag.servicio`.

| Archivo | Qué hace |
|---|---|
| `bot.py` | Comando `tfg-bot`: carga los modelos, recibe las preguntas por *polling* y responde con sus fuentes. Atiende los comandos `/start`, `/ayuda` (`/help`) y `/fuentes` (`/sources`). Solo atiende a los usuarios y grupos permitidos en `.env`, guarda cada consulta en el log y avisa si Ollama o Qdrant no están disponibles. |
| `__init__.py` | Vacío: marca la carpeta como paquete. |

Necesita `TELEGRAM_BOT_TOKEN` y, al menos, un ID en `TELEGRAM_USUARIOS_PERMITIDOS` o
`TELEGRAM_GRUPOS_PERMITIDOS`; si no hay ninguno, arranca pero no responde a nadie.

El idioma de los textos sale del `language_code` del usuario: inglés si empieza por `en` y
español en otro caso. Es el mismo idioma en el que se pide la respuesta al RAG.

| Comando | Qué responde |
|---|---|
| `/start` | Saludo con el nombre del juego (`nombre` del corpus activo) y una referencia a `/ayuda` o `/help`. |
| `/ayuda`, `/help` | Cómo preguntar, qué documentos usa, qué hace si no encuentra la respuesta y los comandos. Incluye una pregunta de ejemplo si el corpus define `ejemplo_es` y `ejemplo_en`. |
| `/fuentes`, `/sources` | Los fragmentos citados en la última respuesta del chat: documento, páginas, sección y un extracto de hasta `MAX_EXTRACTO_FUENTES` caracteres. Manda una cabecera y un mensaje por cita, cada uno recortado a 4096 caracteres (el límite de Telegram), así que no se pierde ninguna fuente. Si el chat aún no ha preguntado nada, o la última respuesta fue una abstención, lo dice. |

Cada respuesta guarda sus citas en `chat_data["ultimas_citas"]`: son por chat (en un grupo, de
la última pregunta de cualquiera) y solo en memoria, así que se pierden al reiniciar el bot. En
la respuesta normal el texto de cada cita se recorta a `MAX_TEXTO_CITA` (200) caracteres;
`/fuentes` muestra un extracto más largo.
