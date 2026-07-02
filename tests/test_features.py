"""tests/test_features.py — Tests de src/features/feature_engineering.py"""

from __future__ import annotations

import pandas as pd
import pytest

from src.exceptions import FeatureEngineeringError
from src.features import feature_engineering as fe


def test_encode_edad_limites_y_solapamiento_preservado(fe_params):
    """Verifica el bucketing de Edad, incluyendo que 14-18 termina en 'Joven' (4)
    por sobreescritura secuencial, tal como en el notebook original.
    """
    df = pd.DataFrame({"Edad": [0, 4, 5, 11, 12, 13, 14, 18, 19, 26, 27, 59, 60, 90]})
    resultado = fe.encode_edad(df, fe_params["edad_bins"])
    esperado = [1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6]
    assert resultado.tolist() == esperado


def test_encode_glucosa(fe_params):
    df = pd.DataFrame({"Promedio_nivel_glucosa": [50, 99.9, 100, 125, 126, 300]})
    resultado = fe.encode_glucosa(df, fe_params["glucosa_bins"])
    assert resultado.tolist() == [1, 1, 2, 2, 3, 3]


def test_encode_imc(fe_params):
    df = pd.DataFrame({"IMC": [15, 18.4, 18.5, 24.9, 25, 29.9, 30, 45]})
    resultado = fe.encode_imc(df, fe_params["imc_bins"])
    assert resultado.tolist() == [1, 1, 2, 2, 3, 3, 4, 4]


def test_encode_estado_civil_ok(fe_params):
    df = pd.DataFrame({"Estados_civil": ["Si", "No"]})
    resultado = fe.encode_estado_civil(df, fe_params["estado_civil_map"])
    assert resultado.tolist() == [1, 2]


def test_encode_estado_civil_valor_no_mapeado_lanza(fe_params):
    df = pd.DataFrame({"Estados_civil": ["Divorciado"]})
    with pytest.raises(FeatureEngineeringError, match="sin mapeo"):
        fe.encode_estado_civil(df, fe_params["estado_civil_map"])


def test_encode_tipo_trabajo_ok(fe_params):
    df = pd.DataFrame({"Tipo_trabajo": ["Emprendedor", "cuidar_ninos"]})
    resultado = fe.encode_tipo_trabajo(df, fe_params["tipo_trabajo_map"])
    assert resultado.tolist() == [1, 4]


def test_encode_tipo_trabajo_valor_no_mapeado_lanza(fe_params):
    df = pd.DataFrame({"Tipo_trabajo": ["Astronauta"]})
    with pytest.raises(FeatureEngineeringError, match="sin mapeo"):
        fe.encode_tipo_trabajo(df, fe_params["tipo_trabajo_map"])


def test_engineer_features_agrega_columnas_esperadas(raw_df, fe_params):
    df = raw_df.copy()
    df["IMC"] = df["IMC"].fillna(df["IMC"].mean())
    resultado = fe.engineer_features(df, fe_params)
    for col in [
        "Edad_Encoded",
        "Gluocosa_Encoded",
        "IMC_Encoded",
        "Estado_Encoded",
        "TipoTrabajo_Encoded",
    ]:
        assert col in resultado.columns


def test_select_model_dataset_filtra_columnas(fe_params):
    columnas = fe_params["model_features"] + ["target", "otra"]
    df = pd.DataFrame({c: [0, 1] for c in columnas})
    resultado = fe.select_model_dataset(df, fe_params["model_features"], target="target")
    assert set(resultado.columns) == set(fe_params["model_features"] + ["target"])


def test_select_model_dataset_sin_target_devuelve_solo_features(fe_params):
    columnas = fe_params["model_features"] + ["target"]
    df = pd.DataFrame({c: [0, 1] for c in columnas})
    resultado = fe.select_model_dataset(df, fe_params["model_features"])
    assert set(resultado.columns) == set(fe_params["model_features"])


def test_select_model_dataset_lanza_si_falta_columna(fe_params):
    df = pd.DataFrame({"solo_una": [1, 2]})
    with pytest.raises(FeatureEngineeringError, match="Faltan columnas"):
        fe.select_model_dataset(df, fe_params["model_features"])
