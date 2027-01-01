# Manual de la imagen Docker del asistente de reglas

Cómo poner en marcha todo el sistema con una sola orden, `docker compose up -d`, desde la raíz
del repositorio. Es la alternativa a la instalación con venv y systemd de
[deploy/service](../service/README.md): no hace falta instalar Python, PyTorch ni crear un entorno
virtual en la máquina.

| Fichero | Qué es |
|---|---|
| `docker-compose.prod.yml` (raíz) | **Producción**: los cinco servicios de abajo. |
| `docker-compose.dev.yml` (raíz) | **Desarrollo**: solo Ollama y Qdrant, para usarlos desde el venv. |
| `Dockerfile`, `.dockerignore` (raíz) | Imagen `amrod82/tfg-rag-bot`. |
| `deploy/docker/preparar.py` | Lo que ejecuta el servicio `preparar`. |
| `deploy/docker/README.md` | Este manual. |

Qué compose usa `docker compose` lo decide la variable `COMPOSE_FILE` del `.env` (apartado 3),
así que en cada máquina las órdenes son las mismas, sin `-f`. Los dos ficheros comparten nombres
de contenedor, puertos y volúmenes: en una misma carpeta el índice y el LLM de desarrollo se
reutilizan en producción, pero no se pueden levantar los dos a la vez.

```
docker compose up -d
│
├── ollama    (ollama/ollama:0.40.10)  LLM                       
├── vectordb  (qdrant/qdrant:v1.20.0)  colección de fragmentos   
├── tests     pytest dentro de la imagen del proyecto            
├── preparar  preparar.py: descarga el LLM, ingesta e
│             indexado, saltando lo que ya esté hecho            
└── bot       tfg-bot (bge-m3 + reranker en la GPU)              
```

Si `tests` o `preparar` fallan, el bot no arranca.

---

## 1. Qué lleva la imagen y qué no

| Contenido | Dónde | En la imagen |
|---|---|---|
| Código (`src/`), comandos `tfg-*`, dependencias de `.[rag]` con PyTorch y CUDA | `/app` | Sí |
| `config/` (rag.yaml y corpus) | `/app/config` | Sí, y compose monta encima la del repositorio |
| Glosario `data/glosario/glosario.yaml` | `/app/data/glosario` | Sí, y compose monta encima `./data` |
| Preguntas de evaluación `eval/` y tests `tests/` | `/app/eval`, `/app/tests` | Sí (con pytest) |
| Script de arranque `deploy/docker/preparar.py` | `/app/deploy/docker` | Sí |
| PDF de reglas | `data/pdf` del repositorio, en el anfitrión | **No**, tienen copyright |
| Modelos bge-m3 y reranker (~4,5 GB) | volumen `modelos_hf` | **No**, se descargan la primera vez |
| LLM | volumen `ollama_data` (contenedor `ollama`) | **No** |
| Fragmentos indexados | volumen `qdrant_data` (contenedor `qdrant`) | **No** |
| Secretos (`.env`) | anfitrión | **No**, nunca se copian a la imagen |

Detalles del `Dockerfile`:

- Base `python:3.12-slim-trixie`. PyTorch 2.15 se instala desde PyPI y trae sus propias
  bibliotecas de CUDA 13.2, así que no hace falta una imagen base de NVIDIA.
- El proyecto se instala en modo editable (`pip install -e`) en `/app`, igual que en el README:
  el código busca `config/` y `data/` a partir de su ubicación en `src/`.
- Las dependencias se instalan en una capa aparte, antes de copiar el código. Si solo cambias
  código o configuración, la reconstrucción tarda segundos; si cambias `pyproject.toml`, se
  vuelve a descargar todo (unos 5 minutos).
- Corre con el usuario `app` (UID 1000), no como root.
- Tamaño: unos 10 GB en disco (3,4 GB comprimida). Casi todo es PyTorch y CUDA.

---

## 2. Requisitos de la máquina

- Docker Engine con el plugin `compose` (o Docker Desktop con WSL2).
- GPU NVIDIA con un driver que soporte CUDA 13.2 (rama 580 o superior; el servidor usa la 595)
  y NVIDIA Container Toolkit. Compruébalo con:

  ```bash
  docker run --rm --gpus all ubuntu nvidia-smi
  ```

- Unos 30 GB libres: imagen del bot 10 GB, modelos HF 4,5 GB, Llama 3.1 8B 4,9 GB, Ollama y
  Qdrant 2 GB, más los PDF y los datos.
- VRAM: Llama 3.1 8B Q4 ≈ 5,4 GB + bge-m3 y reranker ≈ 2,3 GB ≈ 7,7 GB (cabe en la RTX 3080 de 10 GB).

---

## 3. Preparación

El `.env` y los datos están en la raíz del repositorio, como en desarrollo:

```bash
git clone https://github.com/amrod82/tfg-rag-bot.git
cd tfg-rag-bot
cp .env.example .env
nano .env        # COMPOSE_FILE, QDRANT_API_KEY, TELEGRAM_BOT_TOKEN y los IDs permitidos
```

Variables del `.env`:

| Variable | Para qué |
|---|---|
| `COMPOSE_FILE` | `docker-compose.prod.yml` en el servidor. `.env.example` trae `docker-compose.dev.yml`, el de desarrollo. |
| `QDRANT_API_KEY` | Clave de Qdrant. Obligatoria: sin ella compose no arranca. |
| `TELEGRAM_BOT_TOKEN` | Token de @BotFather. |
| `TELEGRAM_USUARIOS_PERMITIDOS` / `TELEGRAM_GRUPOS_PERMITIDOS` | IDs separados por comas. Vacío = nadie. |
| `CORPUS` | Opcional. `tow` por defecto; `mansiones` para el segundo juego. |
| `HF_HUB_OFFLINE` | Opcional. Ponlo a `1` cuando los modelos ya estén descargados (apartado 4). |

`QDRANT_URL` y `OLLAMA_HOST` **no** van en el `.env`: compose las fija a `http://vectordb:6333` y
`http://ollama:11434`, que son los nombres de los servicios dentro de la red de compose. Dentro
de un contenedor `127.0.0.1` es el propio contenedor, no el anfitrión.

Copia los PDF de reglas a `data/pdf/` (solo hacen falta para la primera ingesta):

```
data/pdf/Warhammer The Old World - Rulebook.pdf
data/pdf/Forces of Fantasy.pdf
data/pdf/Ravening Hordes.pdf
data/pdf/... (FAQ)
```

**Permisos.** El contenedor escribe en `data/` (fragmentos, logs) y en `config/corpus/*/ingest`
(YAML de la exploración) con el UID 1000. En Ubuntu el primer usuario suele ser el 1000
(`id -u` para comprobarlo). Si el tuyo es otro, construye la imagen con tu UID:

```bash
docker compose build --build-arg UID=$(id -u)
docker compose up -d
```

---

## 4. Arrancar todo

```bash
docker compose up -d
```

Todas las órdenes `docker compose` de este manual se lanzan desde la raíz del repositorio, con
`COMPOSE_FILE=docker-compose.prod.yml` en el `.env`. Sin esa línea, añade
`-f docker-compose.prod.yml` detrás de `docker compose`.

La primera vez la orden puede tardar mucho tiempo debido a que debe descargarse los modelos
y no devuelve el control hasta que `preparar` termina, porque el bot depende de él:

1. Construye la imagen (unos 5 minutos, descarga PyTorch y CUDA).
2. Arranca Ollama y Qdrant y espera a que estén sanos.
3. Pasa los tests (`pytest -q`, unos 10 segundos; se excluyen los marcados `lento`).
4. `preparar` descarga en Ollama el modelo de `llm.modelo` de `config/rag.yaml` (4,9 GB),
   ejecuta `tfg-ingest` si falta el fragmento de algún PDF y `tfg-embeddings`, que descarga
   bge-m3 al volumen `modelos_hf`. Al final comprueba que Qdrant tiene todos los fragmentos.
5. Arranca el bot, que descarga el reranker la primera vez.

Cuando el log del bot diga "Bot en ejecución", prueba en Telegram `/start`, `/ayuda`, una
pregunta y `/fuentes`. También se puede preguntar por línea de comandos:

```bash
docker compose run --rm bot tfg-ask "¿Puede marchar una unidad que está a 8 pulgadas de un enemigo?"
```

Las siguientes veces, `docker compose up -d` tarda unos 30 segundos: la imagen está en caché,
los tests se repiten y `preparar` ve que el modelo ya está descargado y que Qdrant ya tiene
todos los fragmentos, así que no hace nada. Desde ese momento los PDF ya no son necesarios.

Cuando los modelos de Hugging Face ya estén en el volumen, añade `HF_HUB_OFFLINE=1` al `.env` y
vuelve a lanzar `docker compose up -d`: así el bot no consulta Hugging Face al arrancar.

`restart: unless-stopped` vuelve a levantar Ollama, Qdrant y el bot tras un fallo o un reinicio
de la máquina, si el servicio `docker` arranca con el sistema (`sudo systemctl enable docker`).
No hace falta la unidad de systemd: si la tenías de la instalación con venv, desactívala con
`sudo systemctl disable --now tfg-bot` o habrá dos bots con el mismo token.

---

## 5. Repetir la ingesta, cambiar de corpus

`preparar` solo reindexa si el índice no coincide con `data/fragmentos`. Para forzarlo, por
ejemplo, tras cambiar la fragmentación:

```bash
FORZAR_INDEXADO=1 docker compose up -d
```

Repite la ingesta con `--forzar` y el indexado. También se puede lanzar cada paso a mano con un
contenedor de un solo uso del servicio `bot`, que comparte red, volúmenes y `.env`:

```bash
docker compose run --rm bot tfg-clean --si      
docker compose run --rm bot tfg-ingest
docker compose run --rm bot tfg-embeddings
```

Para el segundo corpus, pon `CORPUS=mansiones` en el `.env`, sus PDF van en `data/mansiones/pdf/`,
y lanza `docker compose up -d`: `preparar` indexa su colección y el bot pasa a usarla.

---

## 6. Operación diaria

| Tarea | Orden |
|---|---|
| Estado de los tres servicios | `docker compose ps` |
| Logs del bot | `docker compose logs -f --tail 100 bot` |
| Reiniciar el bot (tras cambiar `.env` o `config/`) | `docker compose up -d` (recrea lo que haya cambiado) o `docker compose restart bot` (si solo cambió `config/`) |
| Ver por qué no arrancó el bot | `docker compose ps -a` y `docker compose logs tests preparar` |
| Parar todo | `docker compose down` (los volúmenes y el índice se conservan) |
| Actualizar el código | `git pull && docker compose up -d --build` |
| Consultas registradas | `data/logs/consultas.jsonl` en el anfitrión |
| Abrir una shell en la imagen | `docker compose run --rm bot bash` |
| Uso de GPU | `nvidia-smi` en el anfitrión |

Cambiar de LLM es cambiar `llm.modelo` en `config/rag.yaml`, descargarlo con
`docker compose exec ollama ollama pull <modelo>` y reiniciar el bot, no hace falta reconstruir
la imagen porque `config/` se monta desde el repositorio. Cambiar el modelo de embeddings
obliga a reindexar (apartado 5).

**Evaluación dentro del contenedor.** Los módulos de `src/eval` funcionan igual
(`docker compose run --rm bot python -m eval.respuestas ...`), pero el juez usa `juez.host` de
`config/rag.yaml`, al que no afecta `OLLAMA_HOST`. Se puede cambiar a `http://ollama:11434` para
ejecutarlo aquí.

**Borrar todo**, índice y modelos incluidos: `docker compose down -v`. El siguiente
`docker compose up -d` lo vuelve a preparar todo, pero seguirá necesitando los PDF.

---

## 7. Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `service "tests" didn't complete successfully` | Algún test falla: `docker compose logs tests`. El bot no arranca hasta que pasen. |
| `service "preparar" didn't complete successfully` | `docker compose logs preparar`. Lo más habitual es "No hay PDF en data/pdf" en la primera instalación, o sin red para descargar el LLM. |
| `no configuration file provided: not found` | Falta `COMPOSE_FILE` en el `.env`, o el propio archivo `.env`. Se puede añadir o usar `-f docker-compose.prod.yml`. |
| `required variable QDRANT_API_KEY is missing` | Falta el `.env` o la variable, `cp .env.example .env` y rellénala. |
| Solo arrancan Ollama y Qdrant | `COMPOSE_FILE` apunta a `docker-compose.dev.yml`. |
| `container name "/ollama" is already in use` | Hay contenedores de otra carpeta del repositorio, o de otro proyecto de compose. Ejecuta `docker compose down` allí. |
| `could not select device driver "nvidia"` | Falta NVIDIA Container Toolkit o no se reinició Docker. Se ejecuta `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`. |
| `CUDA driver version is insufficient` / `torch.cuda.is_available()` es `False` | Driver del anfitrión demasiado antiguo para CUDA 13.2, hay que actualizarlo. |
| `No existe /app/data/pdf` | No hay PDF en `data/pdf` del repositorio. |
| `PermissionError` en `/app/data/...` | El UID del contenedor no es el dueño de `data/`, se reconstruye con `--build-arg UID=$(id -u)` o `sudo chown -R $(id -u) data config`. |
| `couldn't connect to 'https://huggingface.co'` | Primera ejecución sin Internet o con `HF_HUB_OFFLINE=1` y el volumen vacío. Quita la variable y vuelve a lanzar con red. |
| El bot no contesta | Comprueba los IDs permitidos en `.env` y `docker compose logs bot`. |
| "El modelo de lenguaje no está disponible" en Telegram | `docker compose ps ollama` y `docker compose logs ollama`. El modelo de `rag.yaml` debe estar descargado, se comprueba con `docker compose exec ollama ollama list`. |
| "La base de reglas no está disponible" | Qdrant parado o colección vacía. Ver `docker compose ps vectordb` y `FORZAR_INDEXADO=1 docker compose up -d`. |
| Qdrant sin puerto en WSL ("ports are not available") | Rango reservado por Windows, ver el apartado 4 del [README principal](../../README.md). |
| `FileNotFoundError` del glosario | Falta `data/glosario/glosario.yaml` en el repositorio del anfitrión. |

---