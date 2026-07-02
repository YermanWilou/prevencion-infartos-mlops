"""src/models/predict.py — Inferencia sobre nuevos registros.

Aplica la misma ingeniería de variables que el pipeline de entrenamiento
(src/features/feature_engineering.py) a un registro crudo antes de invocar
al modelo. Esto permite que la API reciba datos clínicos "crudos" (Edad,
IMC, Estados_civil, etc.) en vez de exigirle al cliente que calcule a mano
los códigos encoded — tal como se ve forzado a hacer el notebook con su
`datos_dummy` de ejemplo.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.exceptions import ModelNotFoundError
from src.features import feature_engineering
from src.features.data_validation import validate_model_ready

log = logging.getLogger(__name__)


def build_features_from_raw(record: dict[str, Any], fe_params: dict[str, Any]) -> pd.DataFrame:
    """Transforma un registro crudo (dict) en un dataframe de 1 fila con las
    mismas features que consume el modelo (Edad_Encoded, IMC_Encoded, etc.).
    """
    df = pd.DataFrame([record])
    return feature_engineering.engineer_features(df, fe_params)


def predict_one(
    modelo: Any,
    record: dict[str, Any],
    fe_params: dict[str, Any],
    model_features: list[str],
    risk_threshold: float = 0.5,
) -> dict[str, Any]:
    """Genera una predicción de riesgo de infarto para un único registro crudo."""
    if modelo is None:
        raise ModelNotFoundError("No hay un modelo cargado para predecir")

    df_features = build_features_from_raw(record, fe_params)
    df_model = feature_engineering.select_model_dataset(df_features, model_features)
    validate_model_ready(df_model, model_features)

    proba = float(modelo.predict_proba(df_model)[0][1])
    decision = "RIESGO_ALTO" if proba >= risk_threshold else "RIESGO_BAJO"

    log.info("Predicción generada: score=%.4f decision=%s", proba, decision)
    return {
        "score_riesgo": round(proba, 4),
        "decision": decision,
        "umbral_usado": risk_threshold,
        "modelo": type(modelo).__name__,
    }
