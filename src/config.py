"""src/config.py — Carga centralizada de params.yaml y configs/config.yaml.

Única fuente de verdad para rutas, hiperparámetros y configuración de
runtime. Los módulos de src/features/ y src/models/ reciben estos valores
como parámetros explícitos (no importan este módulo) para mantenerse puros
y testeables; este módulo lo usan los puntos de orquestación (main.py,
src/api/, tests de integración).
"""

from __future__ import annotations

import logging.config
import os
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
PARAMS_PATH = ROOT_DIR / "params.yaml"
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"
LOGGING_CONFIG_PATH = ROOT_DIR / "configs" / "logging.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


params: dict[str, Any] = _load_yaml(PARAMS_PATH)
config: dict[str, Any] = _load_yaml(CONFIG_PATH)

# --- Reproducibilidad ------------------------------------------------------
SEED: int = params["seed"]

# --- Datos -------------------------------------------------------------------
RAW_DATA_PATH = ROOT_DIR / params["data"]["raw_path"]
TRAIN_DATA_PATH = ROOT_DIR / params["data"]["train_path"]
TEST_DATA_PATH = ROOT_DIR / params["data"]["test_path"]
CSV_SEPARATOR: str = params["data"]["separator"]
ID_COL: str = params["data"]["id_col"]
TARGET: str = params["data"]["target"]

# --- Split ---------------------------------------------------------------------
TEST_SIZE: float = params["split"]["test_size"]
SPLIT_RANDOM_STATE: int = params["split"]["random_state"]
STRATIFY: bool = params["split"]["stratify"]

# --- Preprocesamiento ------------------------------------------------------------
IMC_IMPUTATION_SEED: int = params["preprocessing"]["imc_imputation_seed"]

# --- Feature engineering ---------------------------------------------------------
FE_PARAMS: dict[str, Any] = params["feature_engineering"]
MODEL_FEATURES: list[str] = FE_PARAMS["model_features"]

# --- Balanceo --------------------------------------------------------------------
BALANCEO_PARAMS: dict[str, Any] = params["balanceo"]

# --- Modelos -----------------------------------------------------------------
MODELS_PARAMS: dict[str, Any] = params["models"]
SELECTION_METRIC: str = MODELS_PARAMS["seleccion_metric"]
MODEL_CANDIDATES: list[dict[str, Any]] = MODELS_PARAMS["candidates"]

# --- Quality gate --------------------------------------------------------------
RECALL_MINIMO: float = params["quality_gate"]["recall_minimo"]

# --- MLflow ---------------------------------------------------------------------
# Tracking backend: SQLite local, resuelto siempre a un path absoluto (si
# params.yaml ya trae un URI con esquema -p.ej. para apuntar a un servidor
# remoto- se respeta tal cual). Un path Windows crudo como "C:\...\mlruns"
# NO puede pasarse directo a MLflow: "C" sería interpretado como esquema de
# URI. Por eso también se arma a mano el URI sqlite:/// con forward slashes.
#
# En Docker Compose, `trainer` y `api` corren en contenedores separados del
# de `mlflow`, así que no pueden compartir un mismo archivo SQLite local: la
# variable de entorno MLFLOW_TRACKING_URI (inyectada en docker-compose.yml
# como http://mlflow:5000) tiene prioridad sobre lo definido en params.yaml.
#
# El artifact store (dónde se guardan modelos/figuras de cada run) sí admite
# file:// local, así que se usa una carpeta separada (mlruns/) para eso.
MLFLOW_EXPERIMENT_NAME: str = params["mlflow"]["experiment_name"]

_mlflow_uri_env = os.environ.get("MLFLOW_TRACKING_URI")
_mlflow_uri_raw: str = params["mlflow"]["tracking_uri"]
if _mlflow_uri_env:
    MLFLOW_TRACKING_URI: str = _mlflow_uri_env
elif "://" in _mlflow_uri_raw:
    MLFLOW_TRACKING_URI = _mlflow_uri_raw
else:
    _mlflow_db_path = (ROOT_DIR / _mlflow_uri_raw).resolve().as_posix()
    MLFLOW_TRACKING_URI = f"sqlite:///{_mlflow_db_path}"

MLFLOW_ARTIFACT_LOCATION: str = (ROOT_DIR / params["mlflow"]["artifacts_dir"]).resolve().as_uri()
MLFLOW_REGISTERED_MODEL_NAME: str = params["mlflow"]["registered_model_name"]
MLFLOW_PRODUCTION_STAGE: str = params["mlflow"]["production_stage"]

# --- Rutas de artefactos / runtime (configs/config.yaml) ------------------------
ARTIFACTS_DIR = ROOT_DIR / config["paths"]["artifacts_dir"]
MODEL_PATH = ROOT_DIR / config["paths"]["model_path"]
METRICS_PATH = ROOT_DIR / config["paths"]["metrics_path"]
FIGURES_DIR = ROOT_DIR / config["paths"]["figures_dir"]
CONFUSION_MATRIX_PATH = ROOT_DIR / config["paths"]["confusion_matrix_path"]
ROC_CURVE_PATH = ROOT_DIR / config["paths"]["roc_curve_path"]
PR_CURVE_PATH = ROOT_DIR / config["paths"]["pr_curve_path"]
FEATURE_IMPORTANCE_PATH = ROOT_DIR / config["paths"]["feature_importance_path"]

EVALUATION_PATHS: dict[str, str] = {
    "confusion_matrix_path": str(CONFUSION_MATRIX_PATH),
    "roc_curve_path": str(ROC_CURVE_PATH),
    "pr_curve_path": str(PR_CURVE_PATH),
    "feature_importance_path": str(FEATURE_IMPORTANCE_PATH),
}

API_CONFIG: dict[str, Any] = config["api"]

# --- Crear directorios necesarios ------------------------------------------------
for _dir in (ARTIFACTS_DIR, FIGURES_DIR, TRAIN_DATA_PATH.parent):
    _dir.mkdir(parents=True, exist_ok=True)


def setup_logging() -> None:
    """Configura logging desde configs/logging.yaml (logging.config.dictConfig).

    El archivo de log se resuelve siempre relativo a la raíz del proyecto,
    sin importar desde qué directorio se ejecute el proceso.
    """
    logging_config = _load_yaml(LOGGING_CONFIG_PATH)
    file_handler = logging_config.get("handlers", {}).get("file")
    if file_handler and "filename" in file_handler:
        file_handler["filename"] = str(ROOT_DIR / file_handler["filename"])
    logging.config.dictConfig(logging_config)
