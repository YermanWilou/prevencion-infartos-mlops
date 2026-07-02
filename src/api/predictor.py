"""src/api/predictor.py — Carga del modelo y ejecución de predicciones (singleton).

Al arrancar, intenta cargar el modelo desde el MLflow Model Registry (etapa
Production) — el flujo que pide el PDF ("Integración con Serving: carga el
modelo 'Production'"). Si el tracking server de MLflow no está disponible
(por ejemplo, corriendo la API sin ese contenedor levantado), hace fallback
al artefacto local persistido por el pipeline de entrenamiento
(artifacts/modelo.pkl), replicando el patrón visto en las unidades del
curso (serve/app.py).

El Registry puede tener guardado el modelo con el flavor `sklearn` o
`xgboost` según qué candidato haya ganado (ver src/models/mlflow_tracking.py),
así que se prueban ambos loaders antes de rendirse.
"""

from __future__ import annotations

import logging
from typing import Any

from src import config
from src.exceptions import ModelNotFoundError
from src.models import save_model
from src.models.predict import predict_one

log = logging.getLogger(__name__)


class Predictor:
    """Carga el modelo una única vez (en el startup de la API) y sirve predicciones."""

    def __init__(self) -> None:
        self.modelo: Any = None
        self.metrics: dict[str, Any] = {}
        self.fuente_modelo: str = "sin_cargar"

    def cargar(self) -> None:
        """Carga el modelo desde MLflow Registry (Production) o, si falla, desde disco."""
        try:
            self._cargar_desde_mlflow()
            self.fuente_modelo = "mlflow_registry"
        except Exception as exc:  # noqa: BLE001 — cualquier fallo de MLflow cae a disco
            log.warning(
                "No se pudo cargar el modelo desde MLflow Registry (%s); "
                "usando artefacto local '%s'",
                exc,
                config.MODEL_PATH,
            )
            self._cargar_desde_disco()
            self.fuente_modelo = "artifacts_local"

        log.info(
            "Modelo listo (fuente=%s): %s",
            self.fuente_modelo,
            type(self.modelo).__name__,
        )

    def _cargar_desde_mlflow(self) -> None:
        import mlflow.sklearn
        import mlflow.xgboost

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        model_uri = (
            f"models:/{config.MLFLOW_REGISTERED_MODEL_NAME}/{config.MLFLOW_PRODUCTION_STAGE}"
        )

        try:
            self.modelo = mlflow.xgboost.load_model(model_uri)
        except Exception:  # noqa: BLE001 — no es XGBoost, se intenta sklearn
            self.modelo = mlflow.sklearn.load_model(model_uri)

        if config.METRICS_PATH.exists():
            self.metrics = save_model.load_metrics(config.METRICS_PATH)

    def _cargar_desde_disco(self) -> None:
        self.modelo = save_model.load_model(config.MODEL_PATH)
        self.metrics = save_model.load_metrics(config.METRICS_PATH)

    def predecir(self, record: dict[str, Any]) -> dict[str, Any]:
        """Genera una predicción de riesgo a partir de un registro clínico crudo."""
        if self.modelo is None:
            raise ModelNotFoundError("El modelo no está cargado; llama a cargar() primero")
        return predict_one(
            self.modelo,
            record,
            config.FE_PARAMS,
            config.MODEL_FEATURES,
            config.API_CONFIG["risk_threshold"],
        )


predictor = Predictor()
