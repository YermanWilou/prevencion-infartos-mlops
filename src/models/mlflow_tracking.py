"""src/models/mlflow_tracking.py — Registro de experimentos en MLflow.

Registra TODOS los candidatos entrenados (params.yaml -> models.candidates)
como runs independientes, con sus hiperparámetros, métricas y artefactos.
El mejor candidato (según models.seleccion_metric) se registra en el Model
Registry y se promueve a la etapa configurada (por defecto, Production),
siempre que supere el quality gate (quality_gate.recall_minimo).
"""

from __future__ import annotations

import logging
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.xgboost

from src.exceptions import QualityGateError
from src.models.train import TrainedCandidate

log = logging.getLogger(__name__)


def configure_mlflow(
    tracking_uri: str, experiment_name: str, artifact_location: str | None = None
) -> None:
    """Configura el tracking URI y el experimento activo de MLflow.

    Si el experimento no existe todavía y el tracking es local (SQLite/file),
    se crea con `artifact_location` explícito para que los artefactos queden
    en una ruta absoluta conocida sin importar desde qué directorio corra el
    proceso. Si el tracking es remoto (http/https — caso de docker-compose,
    donde `trainer`/`api` hablan con el contenedor `mlflow`), NO se fuerza
    `artifact_location`: sería una ruta del filesystem del cliente (ej.
    `/app/mlruns` dentro de `trainer`), no del servidor, y rompería la
    resolución de artefactos. En ese caso se deja que el servidor aplique su
    propio `--default-artifact-root`.
    """
    mlflow.set_tracking_uri(tracking_uri)
    es_remoto = tracking_uri.startswith("http://") or tracking_uri.startswith("https://")
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name, artifact_location=None if es_remoto else artifact_location
        )
    mlflow.set_experiment(experiment_name)
    log.info(
        "MLflow configurado: tracking_uri=%s experiment=%s",
        tracking_uri,
        experiment_name,
    )


def _log_model_artifact(tipo_modelo: str, modelo: Any, artifact_path: str) -> None:
    """Loguea el modelo con el flavor de MLflow que corresponda a su tipo."""
    if tipo_modelo == "XGBClassifier":
        mlflow.xgboost.log_model(modelo, artifact_path)
    else:
        mlflow.sklearn.log_model(modelo, artifact_path)


def log_candidate(candidate: TrainedCandidate) -> str:
    """Registra un candidato entrenado como un run de MLflow. Devuelve el run_id."""
    with mlflow.start_run(run_name=candidate.nombre) as run:
        mlflow.set_tag("tipo_modelo", candidate.tipo)
        mlflow.log_params(candidate.params)

        metricas_planas = {k: v for k, v in candidate.metrics.items() if k != "confusion_matrix"}
        mlflow.log_metrics(metricas_planas)
        mlflow.log_dict(
            {"confusion_matrix": candidate.metrics["confusion_matrix"]},
            "confusion_matrix.json",
        )

        _log_model_artifact(candidate.tipo, candidate.modelo, "modelo")

        log.info(
            "Run de MLflow registrado para '%s': run_id=%s",
            candidate.nombre,
            run.info.run_id,
        )
        return run.info.run_id


def log_all_candidates(candidates: list[TrainedCandidate]) -> dict[str, str]:
    """Registra todos los candidatos entrenados. Devuelve {nombre: run_id}."""
    run_ids = {candidate.nombre: log_candidate(candidate) for candidate in candidates}
    log.info("Registrados %d runs en MLflow", len(run_ids))
    return run_ids


def register_best_model(
    best_candidate: TrainedCandidate,
    best_run_id: str,
    registered_model_name: str,
    production_stage: str,
    recall_minimo: float,
) -> str:
    """Promueve el mejor candidato al Model Registry si supera el quality gate.

    Lanza QualityGateError si el Recall del mejor candidato no alcanza el
    umbral mínimo definido en params.yaml -> quality_gate.recall_minimo.
    """
    recall = best_candidate.metrics.get("recall", 0.0)
    if recall < recall_minimo:
        raise QualityGateError(
            f"El mejor modelo ('{best_candidate.nombre}') tiene Recall={recall:.4f}, "
            f"por debajo del umbral mínimo ({recall_minimo}). No se promueve a "
            f"'{production_stage}'."
        )

    model_uri = f"runs:/{best_run_id}/modelo"
    resultado = mlflow.register_model(model_uri=model_uri, name=registered_model_name)

    client = mlflow.MlflowClient()
    client.transition_model_version_stage(
        name=registered_model_name,
        version=resultado.version,
        stage=production_stage,
        archive_existing_versions=True,
    )

    log.info(
        "Modelo '%s' v%s promovido a '%s' (Recall=%.4f >= %.2f)",
        registered_model_name,
        resultado.version,
        production_stage,
        recall,
        recall_minimo,
    )
    return resultado.version
