FROM python:3.12-slim-trixie

LABEL org.opencontainers.image.title="tfg-rag-bot" \
      org.opencontainers.image.description="Asistente de reglas con RAG local (bot de Telegram)" \
      org.opencontainers.image.source="https://github.com/amrod82/tfg-rag-bot" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface \
    CORPUS=tow

WORKDIR /app

# Primero instala las dependencias, pesa aprox 7 GB con PyTorch y CUDA. Solo se rehace si cambia
# el archivo pyproject.toml. Con src/ vacío pip instala las dependencias pero ningún paquete.
COPY pyproject.toml README.md ./
RUN mkdir src && pip install -e ".[dev,rag]"

ARG UID=1000
RUN useradd --create-home --uid ${UID} app

# Copiamos el código fuente y los archivos de configuración.
COPY src/ src/
COPY config/ config/
COPY eval/ eval/
COPY tests/ tests/
COPY deploy/docker/preparar.py deploy/docker/
# Del glosario solo hace falta el YAML ya generado.
COPY data/glosario/glosario.yaml data/glosario/
RUN pip install --no-deps -e . \
    && mkdir -p data/pdf data/logs "$HF_HOME" \
    && chown -R app:app /app "$HF_HOME" /home/app

USER app

# Por defecto arranca el bot.
CMD ["tfg-bot"]
