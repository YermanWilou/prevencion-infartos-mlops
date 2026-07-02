"""src/models/save_model.py — Persistencia del modelo ganador y sus metadatos.

El modelo se guarda en pickle (misma técnica de serialización usada
implícitamente por el notebook al mantener el objeto en memoria) junto a un
metrics.json con sus métricas — patrón usado por la API para cargar el
modelo en el arranque (ver src/api/predictor.py).
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any

from src.exceptions import ModelNotFoundError

log = logging.getLogger(__name__)


def save_model(modelo: Any, model_path: str | Path) -> None:
    """Serializa el modelo entrenado a disco (pickle)."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(modelo, f)
    log.info("Modelo guardado en %s", model_path)


def save_metrics(metrics: dict[str, Any], metrics_path: str | Path) -> None:
    """Guarda las métricas (y metadata del modelo ganador) como JSON."""
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log.info("Métricas guardadas en %s", metrics_path)


def load_model(model_path: str | Path) -> Any:
    """Carga un modelo persistido con save_model()."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelNotFoundError(f"No se encontró el modelo en {model_path}")
    with open(model_path, "rb") as f:
        return pickle.load(f)


def load_metrics(metrics_path: str | Path) -> dict[str, Any]:
    """Carga las métricas persistidas con save_metrics()."""
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        raise ModelNotFoundError(f"No se encontraron métricas en {metrics_path}")
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)
