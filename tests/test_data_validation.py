"""tests/test_data_validation.py"""

from __future__ import annotations

import pandas as pd
import pytest

from src.exceptions import DataValidationError
from src.features import data_validation


def test_validate_raw_schema_ok(raw_df):
    data_validation.validate_raw_schema(raw_df)  # no debe lanzar


def test_validate_raw_schema_falla_si_falta_columna(raw_df):
    df = raw_df.drop(columns=["IMC"])
    with pytest.raises(DataValidationError, match="Faltan columnas"):
        data_validation.validate_raw_schema(df)


def test_validate_raw_schema_falla_si_target_no_binario(raw_df):
    df = raw_df.copy()
    df.loc[0, "Ataque_cardiaco"] = 5
    with pytest.raises(DataValidationError, match="binario"):
        data_validation.validate_raw_schema(df)


def test_validate_raw_schema_falla_si_id_duplicado(raw_df):
    df = raw_df.copy()
    df.loc[1, "ID"] = df.loc[0, "ID"]
    with pytest.raises(DataValidationError, match="duplicados"):
        data_validation.validate_raw_schema(df)


def test_validate_raw_schema_tolera_nulos_esperados(raw_df):
    assert raw_df["IMC"].isna().sum() > 0
    data_validation.validate_raw_schema(raw_df)  # no debe lanzar por nulos en IMC/Flag_fumador


def test_validate_model_ready_ok():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "target": [0, 1]})
    data_validation.validate_model_ready(df, ["a", "b"], target="target")


def test_validate_model_ready_falla_con_nulos():
    df = pd.DataFrame({"a": [1, None], "b": [3, 4], "target": [0, 1]})
    with pytest.raises(DataValidationError, match="nulos"):
        data_validation.validate_model_ready(df, ["a", "b"], target="target")


def test_validate_model_ready_falla_si_falta_feature():
    df = pd.DataFrame({"a": [1, 2], "target": [0, 1]})
    with pytest.raises(DataValidationError, match="Faltan columnas"):
        data_validation.validate_model_ready(df, ["a", "b"], target="target")
