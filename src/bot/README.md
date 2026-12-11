# bot

Interfaz de Telegram del asistente. No tiene lógica de RAG propia: usa `rag.servicio`.

| Archivo | Qué hace |
|---|---|
| `bot.py` | Comando `tfg-bot`: carga los modelos, recibe las preguntas por *polling* y responde con sus fuentes. Solo atiende a los usuarios y grupos permitidos en `.env`, guarda cada consulta en el log y avisa si Ollama o Qdrant no están disponibles. |
| `__init__.py` | Vacío: marca la carpeta como paquete. |

Necesita `TELEGRAM_BOT_TOKEN` y, al menos, un ID en `TELEGRAM_USUARIOS_PERMITIDOS` o
`TELEGRAM_GRUPOS_PERMITIDOS`; si no hay ninguno, arranca pero no responde a nadie.
