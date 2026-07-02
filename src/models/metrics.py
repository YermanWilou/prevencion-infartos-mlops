"""src/models/metrics.py — Cálculo centralizado de métricas de clasificación.

El notebook original calculaba accuracy/confusion_matrix/classification_report
por separado en cada celda de modelo, con tablas de resultados finales
hardcodeadas a mano. Aquí se centraliza el cálculo para que sea el mismo
código, ejecutado en vivo, el que produce las métricas de todos los
candidatos y del modelo servido en producción.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

log = logging.getLogger(__name__)


def compute_metrics(y_true: Any, y_pred: Any, y_proba: np.ndarray | None = None) -> dict[str, Any]:
    """Calcula el set estándar de métricas de clasificación binaria del proyecto.

    Incluye Accuracy, Precision, Recall, F1 y, si se entrega `y_proba`,
    ROC-AUC. La matriz de confusión se agrega como lista serializable.
    """
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }
    if y_proba is not None:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba)), 4)

    matriz = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = matriz.tolist()

    log.info(
        "Métricas: accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f roc_auc=%s",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics.get("roc_auc", "N/A"),
    )
    return metrics
