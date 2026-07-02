"""tests/test_training.py — Tests de src/models/train.py y src/models/metrics.py"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.exceptions import ModelTrainingError
from src.models import metrics as metrics_mod
from src.models.train import (
    TrainedCandidate,
    build_model,
    select_best_candidate,
    train_all_candidates,
    train_candidate,
)


@pytest.fixture
def datos_clasificacion():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + X["b"] > 0).astype(int), name="target")
    corte = 150
    return X.iloc[:corte], y.iloc[:corte], X.iloc[corte:], y.iloc[corte:]


def test_compute_metrics_valores_esperados():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    resultado = metrics_mod.compute_metrics(y_true, y_pred)
    assert resultado["accuracy"] == 0.75
    assert resultado["recall"] == 1.0
    assert "confusion_matrix" in resultado


def test_compute_metrics_incluye_roc_auc_si_hay_proba():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    y_proba = [0.1, 0.6, 0.7, 0.9]
    resultado = metrics_mod.compute_metrics(y_true, y_pred, y_proba)
    assert "roc_auc" in resultado


def test_build_model_tipo_no_soportado():
    with pytest.raises(ModelTrainingError, match="no soportado"):
        build_model("ModeloInexistente", {})


def test_build_model_ok():
    modelo = build_model("DecisionTreeClassifier", {"random_state": 123})
    assert modelo.random_state == 123


def test_train_candidate_entrena_y_calcula_metricas(datos_clasificacion):
    X_train, y_train, X_test, y_test = datos_clasificacion
    cfg = {
        "nombre": "arbol_test",
        "tipo": "DecisionTreeClassifier",
        "params": {"random_state": 123},
    }
    resultado = train_candidate(cfg, X_train, y_train, X_test, y_test)
    assert isinstance(resultado, TrainedCandidate)
    assert 0 <= resultado.metrics["accuracy"] <= 1
    assert "roc_auc" in resultado.metrics


def test_train_candidate_tipo_invalido_lanza(datos_clasificacion):
    X_train, y_train, X_test, y_test = datos_clasificacion
    cfg = {"nombre": "malo", "tipo": "NoExiste", "params": {}}
    with pytest.raises(ModelTrainingError):
        train_candidate(cfg, X_train, y_train, X_test, y_test)


def test_train_all_candidates_entrena_todos(datos_clasificacion):
    X_train, y_train, X_test, y_test = datos_clasificacion
    candidatos = [
        {
            "nombre": "arbol",
            "tipo": "DecisionTreeClassifier",
            "params": {"random_state": 123},
        },
        {
            "nombre": "bosque",
            "tipo": "RandomForestClassifier",
            "params": {"random_state": 123, "n_estimators": 5},
        },
    ]
    resultados = train_all_candidates(candidatos, X_train, y_train, X_test, y_test)
    assert len(resultados) == 2


def test_select_best_candidate_elige_mayor_metrica():
    c1 = TrainedCandidate("a", "DecisionTreeClassifier", {}, modelo=None, metrics={"recall": 0.5})
    c2 = TrainedCandidate("b", "DecisionTreeClassifier", {}, modelo=None, metrics={"recall": 0.9})
    mejor = select_best_candidate([c1, c2], metric="recall")
    assert mejor.nombre == "b"


def test_select_best_candidate_lista_vacia_lanza():
    with pytest.raises(ModelTrainingError, match="No hay candidatos"):
        select_best_candidate([])
