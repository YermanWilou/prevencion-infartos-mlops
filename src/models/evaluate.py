"""src/models/evaluate.py — Evaluación visual del modelo ganador.

Genera y persiste en reportes/figures/ las figuras que exige el PDF:
matriz de confusión, curva ROC, curva Precision-Recall y feature
importance. El notebook original solo imprimía texto (accuracy,
confusion_matrix, classification_report) — esto es infraestructura de
reporting exigida como buena práctica de evaluación, no un cambio al
modelo en sí.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
)

log = logging.getLogger(__name__)


def plot_confusion_matrix(y_true: Any, y_pred: Any, output_path: str | Path) -> None:
    """Genera y guarda la matriz de confusión."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matriz = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=["No Ataque", "Ataque"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title("Matriz de Confusión")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Matriz de confusión guardada en %s", output_path)


def plot_roc_curve(y_true: Any, y_proba: Any, output_path: str | Path) -> None:
    """Genera y guarda la curva ROC."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax, name="Modelo")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Azar")
    ax.set_title("Curva ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Curva ROC guardada en %s", output_path)


def plot_pr_curve(y_true: Any, y_proba: Any, output_path: str | Path) -> None:
    """Genera y guarda la curva Precision-Recall."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, ax=ax, name="Modelo")
    ax.set_title("Curva Precision-Recall")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Curva Precision-Recall guardada en %s", output_path)


def plot_feature_importance(modelo: Any, feature_names: list[str], output_path: str | Path) -> None:
    """Genera y guarda el gráfico de importancia de features (si el modelo lo soporta)."""
    if not hasattr(modelo, "feature_importances_"):
        log.warning(
            "El modelo %s no expone feature_importances_; se omite el gráfico",
            type(modelo).__name__,
        )
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    importancias = pd.Series(modelo.feature_importances_, index=feature_names).sort_values()

    fig, ax = plt.subplots(figsize=(7, 5))
    importancias.plot(kind="barh", ax=ax, color="#2E86AB")
    ax.set_title("Importancia de Features")
    ax.set_xlabel("Importancia")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    log.info("Feature importance guardado en %s", output_path)


def build_classification_report(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Retorna el classification_report como dict (para loguear/serializar)."""
    return classification_report(y_true, y_pred, digits=3, output_dict=True, zero_division=0)


def evaluate_and_plot(
    modelo: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    paths: dict[str, str],
) -> dict[str, Any]:
    """Genera todas las figuras de evaluación y devuelve el classification report."""
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1] if hasattr(modelo, "predict_proba") else None

    plot_confusion_matrix(y_test, y_pred, paths["confusion_matrix_path"])
    if y_proba is not None:
        plot_roc_curve(y_test, y_proba, paths["roc_curve_path"])
        plot_pr_curve(y_test, y_proba, paths["pr_curve_path"])
    plot_feature_importance(modelo, feature_names, paths["feature_importance_path"])

    reporte = build_classification_report(y_test, y_pred)
    log.info("Evaluación completa generada (figuras + classification report)")
    return reporte
