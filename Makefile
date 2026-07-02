PYTHON := .venv/Scripts/python
COMPOSE_FILE := docker-compose.yml

.PHONY: help install lint format test prepare-data train dvc-repro mlflow-ui api \
	docker-build docker-up docker-down docker-logs clean

help:
	@echo "Targets disponibles:"
	@echo "  install       - crea el venv e instala requirements.txt"
	@echo "  lint          - flake8 + isort --check + black --check"
	@echo "  format        - aplica isort + black"
	@echo "  test          - corre pytest"
	@echo "  prepare-data  - etapa 1 del pipeline (raw -> processed)"
	@echo "  train         - etapa 2 del pipeline (processed -> modelo + MLflow)"
	@echo "  dvc-repro     - corre el pipeline completo vía DVC"
	@echo "  mlflow-ui     - levanta la UI de MLflow en localhost:5000"
	@echo "  api           - levanta la API local con uvicorn --reload"
	@echo "  docker-build  - construye las imágenes (api + trainer)"
	@echo "  docker-up     - levanta mlflow + trainer + api con docker compose"
	@echo "  docker-down   - detiene y limpia el stack de docker compose"
	@echo "  docker-logs   - sigue los logs del stack"
	@echo "  clean         - borra artefactos generados"

install:
	python -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

lint:
	$(PYTHON) -m flake8 src/ tests/ main.py --config=setup.cfg
	$(PYTHON) -m isort --check-only src/ tests/ main.py
	$(PYTHON) -m black --check src/ tests/ main.py

format:
	$(PYTHON) -m isort src/ tests/ main.py
	$(PYTHON) -m black src/ tests/ main.py

test:
	$(PYTHON) -m pytest

prepare-data:
	$(PYTHON) main.py prepare-data

train:
	$(PYTHON) main.py train

dvc-repro:
	$(PYTHON) -m dvc repro

mlflow-ui:
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

api:
	$(PYTHON) -m uvicorn src.api.app:app --reload --port 8000

docker-build:
	docker compose -f $(COMPOSE_FILE) build

docker-up:
	docker compose -f $(COMPOSE_FILE) up --build

docker-down:
	docker compose -f $(COMPOSE_FILE) down

docker-logs:
	docker compose -f $(COMPOSE_FILE) logs -f

clean:
	rm -rf artifacts/* mlruns mlflow.db mlflow.db-* pipeline_run.log
	rm -rf reportes/figures/*.png data/processed/*.csv
	rm -rf .pytest_cache .coverage
	find . -name "__pycache__" -type d -exec rm -rf {} +
