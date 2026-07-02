# Dockerfile — Sirve la API de predicción (multi-stage).
# La imagen NO entrena el modelo: usa el que dejó el servicio `trainer`
# (ver Dockerfile.trainer y docker-compose.yml) en el volumen compartido
# artifacts/, o el registrado en MLflow (Model Registry, etapa Production).

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


FROM base AS api

COPY src/ ./src/
COPY configs/ ./configs/
COPY params.yaml .
COPY main.py .

# Directorios esperados por src/config.py; quedan vacíos si no se montan
# como volumen (docker-compose sí los monta).
RUN mkdir -p artifacts data/raw data/processed reportes/figures mlruns

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
