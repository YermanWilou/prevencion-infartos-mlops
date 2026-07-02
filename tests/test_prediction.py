"""tests/test_prediction.py — Tests de src/models/predict.py"""

from __future__ import annotations

import numpy as np
import pytest

from src.exceptions import ModelNotFoundError
from src.models.predict import build_features_from_raw, predict_one


class ModeloFalso:
    """Modelo dummy con predict_proba fijo, para testear predict_one sin entrenar nada."""

    def predict_proba(self, X):
        return np.array([[0.3, 0.7]] * len(X))


REGISTRO_EJEMPLO = {
    "Edad": 61,
    "Promedio_nivel_glucosa": 130.0,
    "IMC": 31.2,
    "Estados_civil": "Si",
    "Tipo_trabajo": "Empresa_privada",
    "Flag_hipertension": 1,
    "Flag_problem_cardiaco": 0,
}


def test_build_features_from_raw_genera_columnas_encoded(fe_params):
    df = build_features_from_raw(REGISTRO_EJEMPLO, fe_params)
    assert df.loc[0, "Edad_Encoded"] == 6
    assert df.loc[0, "IMC_Encoded"] == 4


def test_predict_one_riesgo_alto(fe_params):
    resultado = predict_one(
        ModeloFalso(),
        REGISTRO_EJEMPLO,
        fe_params,
        fe_params["model_features"],
        risk_threshold=0.5,
    )
    assert resultado["decision"] == "RIESGO_ALTO"
    assert resultado["score_riesgo"] == 0.7
    assert resultado["modelo"] == "ModeloFalso"


def test_predict_one_riesgo_bajo_con_umbral_alto(fe_params):
    resultado = predict_one(
        ModeloFalso(),
        REGISTRO_EJEMPLO,
        fe_params,
        fe_params["model_features"],
        risk_threshold=0.9,
    )
    assert resultado["decision"] == "RIESGO_BAJO"


def test_predict_one_sin_modelo_lanza(fe_params):
    with pytest.raises(ModelNotFoundError):
        predict_one(None, REGISTRO_EJEMPLO, fe_params, fe_params["model_features"])
