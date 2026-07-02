"""main.py — Entrypoint CLI del pipeline de prevención de infartos.

Uso:
    python main.py prepare-data   # raw -> validar -> limpiar -> features -> split -> balancear
    python main.py train          # processed/*.csv -> entrenar candidatos -> MLflow -> artifacts/
    python main.py                # equivalente a correr ambas etapas en secuencia (default: all)

Cada subcomando es también el `cmd` de una etapa en dvc.yaml, para que
`dvc repro` reconstruya el pipeline completo de forma reproducible.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import pandas as pd

from src import config
from src.exceptions import PrevencionInfartosError
from src.features import data_validation, feature_engineering, preprocessing, split_data
from src.models import evaluate, mlflow_tracking, save_model, train

log = logging.getLogger(__name__)


def prepare_data() -> None:
    """Etapa 1: raw -> validación -> limpieza -> features -> split -> balanceo -> processed/."""
    log.info("=== Etapa: prepare-data ===")
    inicio = time.time()

    df = preprocessing.load_raw_data(str(config.RAW_DATA_PATH), separator=config.CSV_SEPARATOR)
    data_validation.validate_raw_schema(df)

    df = preprocessing.preprocess(df, imc_seed=config.IMC_IMPUTATION_SEED)
    df = feature_engineering.engineer_features(df, config.FE_PARAMS)
    df_model = feature_engineering.select_model_dataset(
        df, config.MODEL_FEATURES, target=config.TARGET
    )
    data_validation.validate_model_ready(df_model, config.MODEL_FEATURES, target=config.TARGET)

    df_train, df_test = split_data.split_train_test(
        df_model,
        target=config.TARGET,
        test_size=config.TEST_SIZE,
        random_state=config.SPLIT_RANDOM_STATE,
        stratify=config.STRATIFY,
    )
    df_train_bal = split_data.balancear(
        df_train,
        target=config.TARGET,
        metodo=config.BALANCEO_PARAMS["metodo"],
        random_state=config.BALANCEO_PARAMS["random_state"],
        smote_k_neighbors=config.BALANCEO_PARAMS["smote_k_neighbors"],
    )

    config.TRAIN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_train_bal.to_csv(config.TRAIN_DATA_PATH, index=False)
    df_test.to_csv(config.TEST_DATA_PATH, index=False)

    log.info(
        "prepare-data OK en %.2fs (train=%d, test=%d)",
        time.time() - inicio,
        len(df_train_bal),
        len(df_test),
    )


def train_pipeline() -> None:
    """Etapa 2: processed/*.csv -> entrenar candidatos -> MLflow -> mejor modelo -> artifacts/."""
    log.info("=== Etapa: train ===")
    inicio = time.time()

    df_train = pd.read_csv(config.TRAIN_DATA_PATH)
    df_test = pd.read_csv(config.TEST_DATA_PATH)

    X_train = df_train.drop(columns=[config.TARGET])
    y_train = df_train[config.TARGET]
    X_test = df_test.drop(columns=[config.TARGET])
    y_test = df_test[config.TARGET]

    resultados = train.train_all_candidates(
        config.MODEL_CANDIDATES, X_train, y_train, X_test, y_test
    )
    mejor = train.select_best_candidate(resultados, metric=config.SELECTION_METRIC)

    mlflow_tracking.configure_mlflow(
        config.MLFLOW_TRACKING_URI,
        config.MLFLOW_EXPERIMENT_NAME,
        config.MLFLOW_ARTIFACT_LOCATION,
    )
    run_ids = mlflow_tracking.log_all_candidates(resultados)
    mlflow_tracking.register_best_model(
        mejor,
        run_ids[mejor.nombre],
        config.MLFLOW_REGISTERED_MODEL_NAME,
        config.MLFLOW_PRODUCTION_STAGE,
        config.RECALL_MINIMO,
    )

    reporte = evaluate.evaluate_and_plot(
        mejor.modelo, X_test, y_test, config.MODEL_FEATURES, config.EVALUATION_PATHS
    )

    save_model.save_model(mejor.modelo, config.MODEL_PATH)
    metadata = {
        "modelo_ganador": mejor.nombre,
        "tipo_modelo": mejor.tipo,
        "params": mejor.params,
        **mejor.metrics,
        "classification_report": reporte,
        "todos_los_candidatos": {r.nombre: r.metrics for r in resultados},
    }
    save_model.save_metrics(metadata, config.METRICS_PATH)

    log.info(
        "train OK en %.2fs. Ganador: '%s' (Recall=%.4f)",
        time.time() - inicio,
        mejor.nombre,
        mejor.metrics["recall"],
    )


STAGES = {
    "prepare-data": prepare_data,
    "train": train_pipeline,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de prevención de infartos")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=[*STAGES.keys(), "all"],
        help="Etapa a ejecutar (default: all)",
    )
    args = parser.parse_args()

    config.setup_logging()

    etapas = list(STAGES.values()) if args.stage == "all" else [STAGES[args.stage]]
    try:
        for etapa in etapas:
            etapa()
    except PrevencionInfartosError as exc:
        log.error("Pipeline detenido: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
