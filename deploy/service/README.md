# Instalación desde cero del asistente de reglas en un servidor Linux

Guía para dejar el bot de Telegram funcionando como servicio en una máquina Linux, en
este caso con Ubuntu 26.04 LTS. 
Todo vive en el mismo servidor:
Ollama (LLM), Qdrant (vectores), bge-m3 y el reranker (GPU) y el propio bot.

Máquina de referencia: el servidor de la RTX 3080 (10 GB), usuario `jjarjona82`.

---

## 0. Qué se instala y cómo queda

| Componente | Dónde corre | Puerto | Arranque |
|---|---|---|---|
| Driver NVIDIA 595 (server) | sistema | — | kernel |
| Docker Engine + Compose | sistema | — | `docker.service` |
| NVIDIA Container Toolkit | sistema | — | da la GPU a los contenedores |
| Ollama 0.40.10 + `llama3.1:8b` (Q4_K_M) | contenedor `ollama` | `127.0.0.1:11434` | `restart: unless-stopped` |
| Qdrant v1.20.0 | contenedor `qdrant` | `127.0.0.1:6333` | `restart: unless-stopped` |
| Bot (`tfg-bot`), bge-m3 y bge-reranker-v2-m3 | venv de Python, usuario `jjarjona82` | ninguno | `tfg-bot.service` (systemd) |

- No se abrirá ningún puerto a la red. Ollama y Qdrant escuchan solo en `127.0.0.1`, y el bot
  usa polling, es decir, es él quien sale a `api.telegram.org`.
- Presupuesto de VRAM (requisito C1): Llama 3.1 8B Q4 ≈ 5,4 GB + bge-m3 y reranker ≈ 2,3 GB
  ≈ 7,7 GB de 10 GB. Con q8_0 (≈ 8,7 GB) no cabe: por eso el modelo pasa a Q4 (paso 8).

Rutas que usa la guía:

```
~/tfg/tfg-rag-bot      repositorio, venv (.venv), data/, .env
/etc/systemd/system/tfg-bot.service
~/.cache/huggingface               bge-m3 y reranker (~4,5 GB)
volúmenes Docker ollama_data, qdrant_data
```

Disco libre recomendado: 40 GB (venv con PyTorch ~7 GB, modelos HF 4,5 GB, Llama 4,9 GB, PDF 0,3 GB, imágenes Docker).

---

## 1. Sistema base

Instala Ubuntu Server 26.04 LTS con el usuario `jjarjona82` y, si quieres administrarlo desde
otro equipo, con OpenSSH. Esto sólo sería necesario para administrar; la aplicación no lo necesita.

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y git curl ca-certificates gnupg build-essential \
                    python3 python3-venv python3-dev
sudo timedatectl set-timezone Europe/Madrid
python3 --version          # Python version >= 3.11
```

Cortafuegos: denegar entradas salvo SSH de administración.

```bash
sudo ufw allow OpenSSH
sudo ufw enable
sudo ufw status
```

---

## 2. Driver NVIDIA

PyTorch 2.15 usa CUDA 13.2 y exige driver ≥ 580. En 26.04 el de servidor es la rama 595.

```bash
sudo ubuntu-drivers list --gpgpu  
```

Comprobamos que aparece la versión 595 y, a continuación, instalamos los controladores:

```bash
sudo ubuntu-drivers install --gpgpu nvidia:595-server
sudo apt install -y nvidia-utils-595-server
sudo reboot
```

Tras reiniciar:

```bash
nvidia-smi        # debe mostrar la GPU NVIDIA, en nuestro caso la RTX 3080, driver 595.x, CUDA 13.x
```

Si `ubuntu-drivers` no ofrece la 595-server, usa la que aparezca con versión ≥ 580.

---

## 3. Docker Engine y Compose

Repositorio oficial de Docker (26.04 "resolute" está soportada):

```bash
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
```

Cierra la sesión y vuelve a entrar para que valga el grupo `docker`. Después:

```bash
docker run --rm hello-world
docker compose version
systemctl is-enabled docker containerd
```

Ambos servicios deben devolver el valor "enabled".

---

## 4. NVIDIA Container Toolkit (GPU en Docker)

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
export NVIDIA_CONTAINER_TOOLKIT_VERSION=1.20.3-1
sudo apt install -y \
  nvidia-container-toolkit=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  nvidia-container-toolkit-base=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container-tools=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container1=${NVIDIA_CONTAINER_TOOLKIT_VERSION}

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Prueba:

```bash
docker info | grep -i runtimes                    
docker run --rm --gpus all ubuntu nvidia-smi      
```

---

## 5. Clonar el repositorio

El repositorio es público.

```bash
mkdir -p ~/tfg && cd ~/tfg
git clone https://github.com/amrod82/tfg-rag-bot.git
cd tfg-rag-bot
```

El clon trae ya el glosario español → inglés (`data/glosario/glosario.yaml`) y los scripts que
lo generan. Es lo único de `data/` que se versiona. Comprueba que está:

```bash
ls -l data/glosario/glosario.yaml
```

---

## 6. Entorno de Python e instalación del proyecto

Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,rag]"          
```

Comprueba que PyTorch ve correctamente la GPU:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Pruebas rápidas. Estas pruebas no necesitan Qdrant, Ollama ni los PDF:

```bash
pytest
```
Deben pasar los 160 tests.

---

## 7. Secretos (`.env`)

Copiamos el archivo .env de ejemplo y ajustamos sus permisos:
```bash
cp .env.example .env
chmod 600 .env
```

Generamos un valor aleatorio que usaremos como api key para QDRANT:
```bash
openssl rand -hex 32 
```

Editamos el archivo .env para añadir los valores de los secretos que necesita la aplicación:
```bash
nano .env
```

En la siguiente tabla mostramos el resumen de lo que necesita la aplicación:

| Variable | Valor |
|---|---|
| `QDRANT_API_KEY` | la clave generada arriba |
| `TELEGRAM_BOT_TOKEN` | el token de @BotFather |
| `TELEGRAM_USUARIOS_PERMITIDOS` | tus IDs de usuario, separados por comas |
| `TELEGRAM_GRUPOS_PERMITIDOS` | IDs de grupo (`-100...`) o vacío |
| `COMPOSE_FILE` | `docker-compose.dev.yml` aquí el bot va en el venv y en Docker solo Qdrant y Ollama |

No hace falta `OLLAMA_HOST` ni `QDRANT_URL`: los valores por defecto (`127.0.0.1:11434` y
`127.0.0.1:6333`) ya son los de este servidor.

---

## 8. Ollama y Qdrant

Levantamos los contenedores de OLLAMA y QDRANT:
```bash
cd ~/tfg/tfg-rag-bot
docker compose up -d
```

Esperamos que OLLAMA esté en un estado Healthy y descargamos el modelo:
```bash
docker compose ps                 
docker exec ollama ollama pull llama3.1:8b
docker exec ollama ollama list
```

Comprobaciones:

```bash
curl -s http://127.0.0.1:11434/api/version
set -a; source .env; set +a
curl -s -H "api-key: $QDRANT_API_KEY" http://127.0.0.1:6333/collections
```

---

## 9. Los datos que no están en el repositorio

La carpeta `data/` está en `.gitignore` porque es la carpeta destinada a tener los PDF 
con copyright y las salidas regenerables. La única excepción es `data/glosario/`, que sí se
versiona. Hay que copiar solo las entradas, una única vez.

| Origen (WSL) | Destino (servidor) |
|---|---|
| `data/pdf/*.pdf` (9 PDF, nombres exactos del [README principal](../../README.md) §5) | `data/pdf/` |
| `data/mansiones/pdf/*.pdf` (2 PDF, opcional) | `data/mansiones/pdf/` |

### El glosario

El corpus `tow` no funciona sin `data/glosario/glosario.yaml`, ya que con él, el LLM traduce al inglés
la pregunta en español usando los términos oficiales. Si falta, `tfg-ask` y `tfg-bot` fallan
al cargarlo. El corpus `mansiones` no lo necesita, porque no traduce.

El glosario viene en el repositorio (paso 5), con sus scripts y la traducción de la comunidad
(`WARHAMMER TOW v5.pdf.txt`), así que no hay que copiar nada ni generarlo. Las formas
en español las propuso Gemini 4 Neon, a partir del reglamento oficial en inglés y de una
traducción no oficial de la comunidad. `build.py` las contrasta con esa traducción. El RAG solo
usa las entradas `traduccion_comunidad` y `uso_jugadores` que no son ambiguas. El detalle está en
el [README principal](../../README.md) §5.

**Prueba de replicabilidad del glosario (opcional).** Se hace desde el clon, sin copiar nada. Si
`git status` muestra cambios en `glosario.yaml`, el glosario no se ha reproducido igual; para volver
a la versión del repositorio: `git checkout -- data/glosario/glosario.yaml`.

```bash
source .venv/bin/activate
python data/glosario/build.py          # reescribe data/glosario/glosario.yaml
python data/glosario/verificar.py      # comprueba el YAML contra el txt
git status --short data/glosario/      # sin cambios en glosario.yaml = reproducible
```

---

## 10. Ingesta (PDF → fragmentos)

Ejecutamos la exploración de los archivos PDF, extraemos los textos y generamos los fragmentos, chunks, 
sobre los que, posteriormente, generaremos los embeddings:
```bash
source .venv/bin/activate
tfg-ingest
```

De forma opcional, podemos repetir el mismo proceso sobre el corpus del juego Mansiones de la 
Locura, segunda edición:
```bash
CORPUS=mansiones tfg-ingest
```

---

## 11. Indexación en Qdrant

Creamos la colección tfg-rag-bot y subimos los puntos:
```bash
tfg-embeddings
```

Al igual que en el paso anterior, podemos repetir el mismo proceso sobre el corpus del juego 
Mansiones de la Locura, segunda edición:
```bash
CORPUS=mansiones tfg-embeddings    
```

Prueba de punta a punta desde la línea de comandos:

```bash
tfg-ask "¿Puede marchar una unidad que está a 8 pulgadas de un enemigo?"
tfg-ask "Can a unit march near the enemy?" --idioma en
```

Opcional sobre el corpus de Mansiones de la locura:
```bash
CORPUS=mansiones tfg-ask "¿Puede un fuego propagarse a través de las paredes?"
```

Con esta pregunta el sistema debe abstenerse:
```bash
tfg-ask "¿Cuál es la capital de Australia?" 
```

Comprobamos que la VRAM usada total está por debajo del límite de 10Gb de la RTX 3080:
```bash
nvidia-smi
```

Si `tfg-ask` falla con `FileNotFoundError` sobre `glosario.yaml`, falta el glosario (paso 9).

**Prueba de replicabilidad de la recuperación** (sin LLM). Lanza todas las preguntas de evaluación
contra Qdrant, aplica el reranker y calcula hit@1, hit@5, hit@10 y MRR, es decir, si las páginas
esperadas salen entre los primeros fragmentos. Las cifras deben coincidir con las del equipo de
desarrollo (`data/eval/recuperacion_reglas_rerank_rrf.json`) salvo algún caso suelto, porque el
reranker va en float16 y cada GPU redondea distinto.

```bash
python -m eval.recuperacion --conjunto todos --rerank
```

---

## 12. El bot como servicio (systemd)

La unidad está versionada en `deploy/service/tfg-bot.service`. Es una plantilla sin usuario ni ruta:
`@USUARIO@` y `@REPO@` se rellenan al instalarla, así que sirve para cualquier usuario y carpeta.

```ini
# Unidad systemd del bot de Telegram (plantilla).
#
# No se copia tal cual. Al instalarla se sustituyen dos marcadores (entre arrobas): USUARIO, el
# usuario que ejecuta el bot, y REPO, la ruta absoluta del repositorio. Así la unidad no depende
# de ningún usuario ni carpeta concretos. La orden de instalación está en el README
# ("Bot como servicio").
#
# Para cambiar algo sin tocar el fichero instalado, por ejemplo el corpus:
#   sudo systemctl edit tfg-bot     y añadir   [Service]  Environment=CORPUS=mansiones

[Unit]
Description=Asistente de reglas TFG (bot de Telegram con RAG)
Documentation=https://github.com/amrod82/tfg-rag-bot
After=network-online.target docker.service
Wants=network-online.target
Requires=docker.service
# Si falla 5 veces en 5 minutos, deja de reintentar (evita un bucle infinito).
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
# Sin Group=: se usa el grupo principal del usuario. HOME es el suyo, y con él ~/.cache/huggingface.
User=@USUARIO@
WorkingDirectory=@REPO@
Environment=CORPUS=tow
Environment=PYTHONUNBUFFERED=1
# Los modelos ya están en ~/.cache/huggingface: no consultar Hugging Face al arrancar.
Environment=HF_HUB_OFFLINE=1
# Espera a que Ollama y Qdrant respondan (tras un reinicio, Docker tarda unos segundos).
ExecStartPre=/usr/bin/curl -sS -o /dev/null --retry 30 --retry-delay 2 --retry-all-errors http://127.0.0.1:11434/api/version
ExecStartPre=/usr/bin/curl -sS -o /dev/null --retry 30 --retry-delay 2 --retry-all-errors http://127.0.0.1:6333/
ExecStart="@REPO@/.venv/bin/tfg-bot"
Restart=on-failure
RestartSec=10
TimeoutStartSec=300
# Endurecimiento básico: sin escalar privilegios y con /usr y /etc de solo lectura.
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full

[Install]
WantedBy=multi-user.target
```

Notas:

- `.env` no se declara en la unidad, ya que el bot lo carga con `load_dotenv()` desde la raíz del
  repositorio (`WorkingDirectory`). Así los secretos siguen en un solo sitio, con permisos 600.
- Las trazas del bot van al journal. El registro de consultas sigue en
  `data/logs/consultas.jsonl`.
- Corre como el usuario que la instala (en nuestro caso, `jjarjona82`), no como root. No necesita
  privilegios: la GPU es accesible para cualquier usuario por defecto.
- Arranca sin conexión a Hugging Face, `HF_HUB_OFFLINE=1`. Los modelos bge-m3 y el reranker tienen que estar ya en `~/.cache/huggingface` de ese usuario. Se descargan con el primer `tfg-ask` (paso 11).

Instalar y arrancar:

Ejecutamos los comandos desde la raíz del repositorio con el usuario del bot, no como root. Esperamos a que journalctl muestre los mensajes "Modelos cargados" y "Bot en ejecución":
```bash
sed -e "s|@USUARIO@|$(id -un)|g" -e "s|@REPO@|$(pwd)|g" deploy/service/tfg-bot.service \
    | sudo tee /etc/systemd/system/tfg-bot.service > /dev/null
sudo systemd-analyze verify /etc/systemd/system/tfg-bot.service
sudo systemctl daemon-reload
sudo systemctl enable --now tfg-bot
systemctl status tfg-bot
journalctl -u tfg-bot -f   
```