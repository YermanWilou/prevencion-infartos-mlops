"""src/models/train.py — Entrenamiento de los modelos candidatos.

Replica exactamente los 5 modelos comparados en el notebook original
(mismas clases, mismos hiperparámetros fijos — ver params.yaml ->
models.candidates: DecisionTree baseline, XGBoost sin/con tuneo manual,
RandomForest sin/con tuneo manual). No se agrega búsqueda de
hiperparámetros ni validación cruzada: el objetivo es llevar esa
comparación a producción, no mejorarla.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.exceptions import ModelTrainingError
from src.models.metrics import compute_metrics

log = logging.getLogger(__name__)

MODEL_REGISTRY: dict[str, type] = {
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
    "XGBClassifier": XGBClassifier,
}


@dataclass
class TrainedCandidate:
    """Resultado de entrenar y evaluar un modelo candidato."""

    nombre: str
    tipo: str
    params: dict[str, Any]
    modelo: Any
    metrics: dict[str, Any] = field(default_factory=dict)


def build_model(tipo: str, params: dict[str, Any]) -> Any:
    """Instancia un modelo a partir de su nombre de clase y sus hiperparámetros."""
    if tipo not in MODEL_REGISTRY:
        raise ModelTrainingError(
            f"Tipo de modelo '{tipo}' no soportado. Disponibles: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[tipo](**params)


def train_candidate(
    candidate_cfg: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> TrainedCandidate:
    """Entrena un único modelo candidato y calcula sus métricas sobre test."""
    nombre = candidate_cfg["nombre"]
    tipo = candidate_cfg["tipo"]
    params = candidate_cfg.get("params", {})

    log.info("Entrenando candidato '%s' (%s) con params=%s", nombre, tipo, params)
    try:
        modelo = build_model(tipo, params)
        modelo.fit(X_train, y_train)
    except ModelTrainingError:
        raise
    except Exception as exc:  # noqa: BLE001 — cualquier fallo de fit() se envuelve
        raise ModelTrainingError(f"Fallo entrenando '{nombre}': {exc}") from exc

    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1] if hasattr(modelo, "predict_proba") else None
    metrics = compute_metrics(y_test, y_pred, y_proba)

    log.info(
        "Candidato '%s' entrenado. Recall=%.4f F1=%.4f",
        nombre,
        metrics["recall"],
        metrics["f1"],
    )
    return TrainedCandidate(nombre=nombre, tipo=tipo, params=params, modelo=modelo, metrics=metrics)


def train_all_candidates(
    candidates_cfg: list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> list[TrainedCandidate]:
    """Entrena todos los modelos candidatos configurados en params.yaml."""
    resultados = [
        train_candidate(candidate_cfg, X_train, y_train, X_test, y_test)
        for candidate_cfg in candidates_cfg
    ]
    log.info("Entrenados %d modelos candidatos", len(resultados))
    return resultados


def select_best_candidate(
    resultados: list[TrainedCandidate], metric: str = "recall"
) -> TrainedCandidate:
    """Selecciona el mejor candidato según la métrica configurada (mayor = mejor)."""
    if not resultados:
        raise ModelTrainingError("No hay candidatos entrenados para seleccionar")

    mejor = max(resultados, key=lambda r: r.metrics.get(metric, float("-inf")))
    log.info(
        "Mejor candidato: '%s' por métrica '%s'=%.4f",
        mejor.nombre,
        metric,
        mejor.metrics.get(metric, float("nan")),
    )
    return mejor
