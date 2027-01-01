# tfg-rag-bot

Asistente de reglas de juegos, configurado por defecto para Warhammer: The Old World, basado en RAG local. Los PDF de reglas se
fragmentan, se indexan en Qdrant con embeddings `BAAI/bge-m3` y un LLM servido por Ollama
responde citando las páginas. Se usa desde la línea de comandos o como bot de Telegram,
instalado con un venv o todo en Docker con una sola orden ([deploy/docker](deploy/docker/README.md)).

```
PDF → tfg-ingest (explore · extract · verify · chunk) → data/fragmentos
    → tfg-embeddings (bge-m3) → Qdrant
pregunta → traducción al inglés (LLM + glosario)
         → bge-m3 + Qdrant + reranker bge-reranker-v2-m3, con la pregunta y con su traducción
         → fusión RRF de las dos listas → umbral → LLM (Ollama) → respuesta con citas
```

## 1. Requisitos

- Linux o WSL2 con Python 3.11 o superior.
- Docker con el plugin `compose` (Qdrant y, opcionalmente, Ollama, o todo el sistema:
  [deploy/docker](deploy/docker/README.md)).
- GPU NVIDIA con CUDA para los embeddings y el reranker (`dispositivo: cuda` en
  `config/rag.yaml`). Sin GPU, cambia `dispositivo` a `cpu` en `embeddings` y `reranker`.
- Un servidor Ollama con el LLM, ya sea en local o en otra máquina (paso 4).
- Los PDF de reglas. No se incluyen en el repositorio porque tienen copyright.
- El glosario español → inglés `data/glosario/glosario.yaml`, obligatorio para el corpus `tow`.
  Viene en el repositorio, junto con todo lo necesario para regenerarlo (paso 5).

## 2. Instalación

Desde la raíz del proyecto:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

| Para qué | Comando |
|---|---|
| Solo ingesta | `pip install -e .` |
| Solo ingesta y sus tests | `pip install -e ".[dev]"` (y `pytest tests/test_ingest_*.py`) |
| Proyecto completo y todos los tests | `pip install -e ".[dev,rag]"` |

La instalación debe ser editable, `-e`, el código localiza `data/` y `config/` a partir de
su propia ubicación en `src/`. Los comandos se lanzan desde la raíz del repositorio.

Sin GPU, instala antes torch para CPU:
`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`

Los modelos `BAAI/bge-m3` y `BAAI/bge-reranker-v2-m3` se descargan de Hugging Face la
primera vez que se usan, tienen un peso aproximado de unos 4,5 GB en `~/.cache/huggingface`.

## 3. Secretos y variables de entorno

```bash
cp .env.example .env
```

| Variable | Uso |
|---|---|
| `QDRANT_API_KEY` | Clave de Qdrant. La usan el contenedor y el cliente. Elige una cualquiera. |
| `TELEGRAM_BOT_TOKEN` | Token del bot que da @BotFather (solo para el bot). |
| `TELEGRAM_USUARIOS_PERMITIDOS` | IDs numéricos de usuario separados por comas. Vacío = nadie. |
| `TELEGRAM_GRUPOS_PERMITIDOS` | IDs de grupo (empiezan por `-100`). Vacío = ningún grupo. |
| `COMPOSE_FILE` | Compose que usa `docker compose` sin `-f`: `docker-compose.dev.yml`, entorno de desarrollo, solo Qdrant y Ollama; es el de `.env.example`, o `docker-compose.prod.yml`, entorno de producción, todo en Docker, ver [deploy/docker](deploy/docker/README.md). |

Estas variables, opcionales, se exportan en la shell y tienen prioridad sobre `config/rag.yaml`:

| Variable | Sustituye a |
|---|---|
| `QDRANT_URL` | `qdrant.url` (por defecto `http://127.0.0.1:6333`) |
| `OLLAMA_HOST` | `llm.host` (por defecto `http://127.0.0.1:11434`); no afecta a `juez.host` |
| `CORPUS` | juego activo, `config/corpus/<CORPUS>.yaml` (por defecto `tow`) |

## 4. Servicios: Qdrant y Ollama

En desarrollo se usa `docker-compose.dev.yml`, que solo tiene Qdrant y Ollama. Las órdenes de
este apartado lo encuentran por `COMPOSE_FILE` en el `.env` (apartado 3); sin esa línea, añade
`-f docker-compose.dev.yml` detrás de `docker compose`.

Qdrant (escucha solo en `127.0.0.1:6333`, datos en el volumen `qdrant_data`):

```bash
docker compose up -d vectordb
```

Si Qdrant arranca sin puerto en WSL con Docker Desktop ("ports are not available"), es el
rango de puertos que Windows reserva. Desde un PowerShell de administrador:
`net stop winnat; netsh int ipv4 add excludedportrange protocol=tcp startport=6333 numberofports=1; net start winnat`
y vuelve a lanzar el `docker compose up`.

Ollama, en una de estas dos formas:

**a) En esta máquina** (contenedor con GPU en `127.0.0.1:11434`, el valor por defecto):

```bash
docker compose up -d ollama
docker exec ollama ollama pull llama3.1:8b-instruct-q8_0
docker exec ollama ollama pull qwen2.5:14b-instruct   # solo para el juez de la evaluación
```

**b) En otro servidor con GPU.** Allí se levanta el mismo `docker compose up -d ollama` y se
descargan los modelos. El puerto de Ollama no tiene autenticación, así que no se abre a la red:
se llega por un túnel SSH y se apunta el RAG a él.

```bash
ssh -N -L 127.0.0.1:11435:127.0.0.1:11434 usuario@servidor &
export OLLAMA_HOST=http://127.0.0.1:11435
```

El modelo del LLM se cambia en `llm.modelo` de `config/rag.yaml` o con `--modelo` en la CLI.

## 5. Datos: los PDF y el glosario

Copia los PDF en `data/pdf/` con exactamente estos nombres (son las claves de
`config/corpus/tow/documentos.yaml`):

- `Warhammer The Old World - Rulebook.pdf`
- `Forces of Fantasy.pdf`
- `Ravening Hordes.pdf`
- `Warhammer The Old World - FAQ y Erratas.pdf`
- `Forces Of Fantasy - FAQ y Erratas.pdf`
- `Ravening Hordes - FAQ y Erratas.pdf`
- `Ravening Hordes – Tomb Kings - FAQ y Erratas.pdf`
- `Armies Of Grand Cathay - FAQ y Erratas.pdf`
- `Arcane Journal - The War of Settra’s Fury.pdf`

`config/corpus/tow/documentos.yaml` indica de cada PDF su tipo, el rango de páginas, el desfase con la
numeración impresa y cómo se fragmenta. Las correcciones manuales de la exploración están en
`config/corpus/tow/ingest/override/`.

### Glosario español → inglés (obligatorio)

El corpus `tow` necesita `data/glosario/glosario.yaml`, indicado en la clave `glosario` de
`config/corpus/tow.yaml`. 
Antes de buscar, el LLM traduce la pregunta al inglés con los términos
oficiales del glosario que aparecen en ella. Si falta el fichero, `tfg-ask`,
`tfg-bot`, `eval.umbral` y `eval.respuestas` fallan al cargarlo. Viene en el repositorio, junto con
lo necesario para regenerarlo. El corpus `mansiones` no lo necesita, porque sus documentos están en español y no
necesitan traducción.

#### Cómo se hizo: propuestas de Gemini

Las formas en español de cada término las propuso Gemini 4 Neon, en diciembre de
2026, a partir del reglamento oficial en inglés y de una traducción al español no oficial hecha
por la comunidad, con las instrucciones de `instrucciones_gem.md`. Se le pasaron los términos en
inglés bloque a bloque (`bloques/`) y, como material de consulta:

- el reglamento oficial en inglés;
- `WARHAMMER TOW v5.pdf.txt`: el texto completo de la traducción de la comunidad;
- `pares_indice.json`: pares inglés → español sacados de los índices alfabéticos de los dos
  reglamentos.

Sus respuestas se pasaron a `fuente/*.txt`, una línea por término:
`en | es1; es2 | tipo | F | contexto | flags`. `F` es la procedencia que declaró Gemini (`C`
traducción de la comunidad, `J` uso de los jugadores, `P` propuesta), y los `flags` marcan
descartes, ambigüedades y excepciones.

Gemini no es fiable por sí solo: cerca del 10 % de los nombres de reglas que propuso eran
inventados. Por eso `build.py` comprueba lo que se puede comprobar:

| `fuente` en el glosario | Cómo se decide | ¿Comprobado? | ¿Lo usa el RAG? |
|---|---|---|---|
| `traduccion_comunidad` | La primera forma en español aparece en el texto de la comunidad. Si Gemini dijo `C` y no aparece, baja a `propuesta`. | Sí, contra el texto de la comunidad | Sí |
| `uso_jugadores` | Gemini dijo `J` | No: es lo que afirmó Gemini | Sí |
| `propuesta` | Gemini dijo `P`, o dijo `C` y no se encontró en el texto | No | No |

El RAG solo usa las entradas `traduccion_comunidad` y `uso_jugadores` que no son ambiguas
(`rag/glosario.py`).

#### Regenerarlo

Todo lo necesario está en `data/glosario/`, incluida la traducción de la comunidad, así que se
regenera desde un clon limpio:

```bash
python data/glosario/build.py        # escribe data/glosario/glosario.yaml
python data/glosario/verificar.py    # lo comprueba; con --corregir baja a "propuesta" lo que no está en el txt
```

| Fichero de `data/glosario/` | Qué es |
|---|---|
| `bloques/bloque_NN.txt` | Los términos en inglés agrupados por tema (lista en `bloques/INDICE.txt`). |
| `fuente/*.txt` | Las propuestas de Gemini, una línea por término. |
| `pares_encabezados.json` | Pares inglés → español de los encabezados de los dos reglamentos. |
| `instrucciones_gem.md`, `pares_indice.json` | Las instrucciones y uno de los ficheros de conocimiento que se dieron a Gemini. |
| `WARHAMMER TOW v5.pdf.txt` | El texto completo de la traducción de la comunidad, el otro fichero de conocimiento de Gemini. `build.py` y `verificar.py` comprueban contra él las entradas `traduccion_comunidad`. |

## 6. Ingesta: de PDF a fragmentos

```bash
tfg-ingest
```

Ejecuta los cuatro pasos sobre todos los PDF de `data/pdf/`:

| Paso | Qué hace | Salida |
|---|---|---|
| `explore` | Analiza la maquetación (márgenes, cabeceras, versión) | `config/corpus/tow/ingest/<pdf>.yaml`, `data/exploracion/` |
| `extract` | Extrae los bloques de texto | `data/bloques/<pdf>.jsonl` |
| `verify` | Comprueba la cobertura frente al texto del PDF | `data/verificacion/` |
| `chunk` | Fragmenta por secciones o entradas de FAQ (tokens de bge-m3) | `data/fragmentos/<pdf>.jsonl` |

Opciones: `--pdf NOMBRE` (sin extensión) para un solo PDF, `--desde PASO` para retomar,
`--forzar` para repetir la exploración y `--sin-verificar`. Cada paso tiene también su
comando (`tfg-explore`, `tfg-extract`, `tfg-verify`, `tfg-chunk`).

Para repetir la ingesta desde cero tras una corrección:

```bash
tfg-clean                 # muestra lo que borraría
tfg-clean --si            # lo borra (nunca toca data/pdf, data/eval ni los override)
```

## 7. Indexación en Qdrant

Con Qdrant levantado y `QDRANT_API_KEY` en `.env`:

```bash
tfg-embeddings
```

Calcula los embeddings de `data/fragmentos/` y los sube a la colección del corpus
(`tfg-rag-bot`), que se crea si no existe. Al terminar compara el número de puntos con el
de fragmentos. Si cambias el modelo de embeddings en `config/rag.yaml`, hay que reindexar.

## 8. Uso

### Línea de comandos

```bash
tfg-ask "¿Puede marchar una unidad que está a 8 pulgadas de un enemigo?"
tfg-ask "Can a unit march near the enemy?" --idioma en
```

Opciones: `--idioma es|en`, `--modelo M`, `--top-k N`, `--json` (registro completo) y
`--sin-log`. Cada consulta se guarda en `data/logs/consultas.jsonl`.

Cómo responde a una pregunta en español sobre reglamentos en inglés:

1. El LLM traduce la pregunta al inglés con los términos oficiales del glosario que aparezcan
   en ella (`rag/traducir.py`). Si la pregunta ya está en el idioma de los documentos, no se traduce.
2. Se busca dos veces, con la pregunta original y con la traducida; cada lista se reordena con
   el reranker y las dos se combinan con RRF (`fusionar()` en `rag/recuperacion.py`).
3. Si ningún fragmento supera el umbral de abstención (puntuación del reranker: 0,35 en `config/rag.yaml`,
   o el `umbral` propio del corpus si lo tiene), responde
   que no lo encuentra sin llamar al LLM. La frase de "no encontrado" sale en el idioma de la pregunta.
4. Si no, el LLM responde en el idioma pedido con los `top_k` fragmentos y cita sus páginas.

### Bot de Telegram

Con `TELEGRAM_BOT_TOKEN` y los IDs permitidos en `.env`:

```bash
tfg-bot
```

Carga los modelos al arrancar y responde por *polling* solo a los usuarios y grupos
permitidos. Cualquier mensaje de texto que no sea un comando se trata como una pregunta. Los
textos del bot salen en inglés si el cliente de Telegram del usuario está en inglés y, si no, en
español.

| Comando | Qué hace |
|---|---|
| `/start` | Saludo con el nombre del juego del corpus activo. |
| `/ayuda` o `/help` | Cómo usar el bot, con una pregunta de ejemplo del corpus (`ejemplo_es` y `ejemplo_en` en `config/corpus/<nombre>.yaml`). |
| `/fuentes` o `/sources` | Los fragmentos citados en la última respuesta del chat, un mensaje por cita, con documento, página, sección y texto. Avisa si aún no ha respondido nada o si la última respuesta fue una abstención. |

Las citas de `/fuentes` se guardan en memoria por chat y se pierden al reiniciar el bot.

### Bot como servicio (systemd)

En un servidor Linux, el bot puede arrancar con el sistema y reiniciarse solo si falla. La unidad
`deploy/service/tfg-bot.service` es una plantilla sin usuario ni ruta: los marcadores `@USUARIO@` y
`@REPO@` se rellenan al instalarla.
La instalación completa en un servidor desde cero (driver, Docker, GPU, datos y servicio) está en
[deploy/service/README.md](deploy/service/README.md).

Antes, ejecuta una vez `tfg-ask` con el usuario que va a correr el bot. Así se descargan bge-m3
y el reranker en su `~/.cache/huggingface`, porque la unidad arranca sin conectarse a Hugging Face
(`HF_HUB_OFFLINE=1`). Después, desde la raíz del repositorio y con ese mismo usuario (no como root):

```bash
sed -e "s|@USUARIO@|$(id -un)|g" -e "s|@REPO@|$(pwd)|g" deploy/service/tfg-bot.service \
    | sudo tee /etc/systemd/system/tfg-bot.service > /dev/null
sudo systemd-analyze verify /etc/systemd/system/tfg-bot.service
sudo systemctl daemon-reload
sudo systemctl enable --now tfg-bot
journalctl -u tfg-bot -f          # espera a "Modelos cargados" y "Bot en ejecución"
```

La unidad espera a que respondan Docker, Ollama y Qdrant. Usa `CORPUS=tow` y se reinicia a los
10 s si el proceso cae. El `.env` lo carga el propio bot desde la raíz del repositorio. Para
cambiar el corpus u otra variable sin editar el fichero instalado, ejecuta `sudo systemctl edit tfg-bot`, añade
`[Service]` y `Environment=CORPUS=mansiones`, y reinicia con `sudo systemctl restart tfg-bot`. Si
mueves el repositorio o cambias de usuario, repite la instalación.

### Todo en Docker

Alternativa sin venv ni systemd, pero con `COMPOSE_FILE=docker-compose.prod.yml` en el `.env`,
`docker compose up -d` levanta Ollama y Qdrant, pasa los tests, descarga el LLM, hace la ingesta
y el indexado si hacen falta y arranca el bot. Manual: [deploy/docker/README.md](deploy/docker/README.md).
No se usa a la vez que el servicio systemd, ya que serían dos bots con el mismo token y daría en error al iniciar.

## 9. Tests

```bash
pytest               # rápidos (necesitan los extras dev y rag)
pytest -m lento      # extraen los PDF completos de data/pdf (unos dos minutos)
```

## 10. Evaluación

Las preguntas están en `eval/` y los resultados se escriben en `data/eval/`. Todas necesitan
Qdrant indexado; las de respuestas necesitan además Ollama.

| Qué | Comando | Salida |
|---|---|---|
| Recuperación (página correcta en el top K) | `python -m eval.recuperacion [--conjunto faq\|reglamento\|todos] [--rerank]` | `recuperacion_reglas.json` (`_rerank_rrf` con `--rerank`) |
| Comparar con un RAG genérico (G0) | `python -m eval.g0` | `g0.json` |
| Expansión de la consulta con el glosario | `python -m eval.expansion` | `expansion.json` |
| Calibrar el umbral de abstención (busca como el bot, con traducción) | `python -m eval.umbral [--desde-json]` | `umbral.json` |
| Generar respuestas | `python -m eval.respuestas [--idioma es\|en] [--modelo M] [--incluir-faq] [--limite N]` | `respuestas_<modelo>_<idioma>.json` |
| Juez LLM (nota 0–2) | `python -m eval.juez --archivo respuestas_<modelo>_<idioma>.json [--modelo M]` | el mismo JSON |
| Métricas: abstención, citas, latencia | `python -m eval.informe --archivo respuestas_<modelo>_<idioma>.json` | por pantalla |
| Validación manual del juez | `python -m eval.validacion exportar --archivo …` y, tras puntuar el CSV, `python -m eval.validacion comparar --archivo …` | `validacion_manual.csv` |

El juez usa `juez.modelo` y `juez.host` de `config/rag.yaml` (`OLLAMA_HOST` no le afecta).

`eval.recuperacion` y `eval.g0` miden solo la búsqueda con la pregunta tal cual, sin traducción;
`eval.umbral` y `eval.respuestas` usan el sistema completo. Los scripts guardan siempre con el
mismo nombre: aparta los JSON anteriores antes de repetir una evaluación si quieres compararlos.

## 11. Otro juego (corpus)

El juego activo se elige con la variable `CORPUS` (por defecto `tow`). Cada
`config/corpus/<nombre>.yaml` define su carpeta de datos, su `documentos.yaml`, la carpeta de
los YAML de ingesta y la colección de Qdrant, así que ingesta, indexación, CLI y bot se lanzan
igual anteponiendo la variable, por ejemplo `CORPUS=mansiones tfg-ingest`. El corpus de
*Las Mansiones de la Locura* (`CORPUS=mansiones`) usa su propio `documentos.yaml` y preguntas en `eval/mansiones/`.

Cada corpus declara también el idioma de sus documentos (`idioma_documentos`) y, si lo tiene, su
glosario (`glosario`). Las preguntas solo se traducen cuando están en otro idioma que los
documentos: en Mansiones, con el reglamento en español, no se traduce nada. Cada corpus puede
fijar su propio `umbral` de abstención, calibrado con `CORPUS=<nombre> python -m eval.umbral`;
Mansiones usa 0,15 porque sus preguntas, cortas y coloquiales, puntúan más bajo en el reranker.

