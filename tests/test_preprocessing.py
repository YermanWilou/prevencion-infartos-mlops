"""tests/test_preprocessing.py"""

from __future__ import annotations

import pandas as pd
import pytest

from src.exceptions import PreprocessingError
from src.features import preprocessing


def test_load_raw_data_lanza_si_no_existe():
    with pytest.raises(PreprocessingError, match="No se encontr"):
        preprocessing.load_raw_data("ruta/inexistente.csv")


def test_impute_imc_reemplaza_todos_los_nulos(raw_df):
    df = preprocessing.impute_imc(raw_df, seed=123)
    assert df["IMC"].isna().sum() == 0
    assert len(df) == len(raw_df)


def test_impute_imc_es_reproducible(raw_df):
    df1 = preprocessing.impute_imc(raw_df, seed=123)
    df2 = preprocessing.impute_imc(raw_df, seed=123)
    pd.testing.assert_series_equal(df1["IMC"], df2["IMC"])


def test_impute_imc_no_toca_valores_no_nulos(raw_df):
    df = preprocessing.impute_imc(raw_df, seed=123)
    mask_no_nulos = raw_df["IMC"].notna()
    pd.testing.assert_series_equal(df.loc[mask_no_nulos, "IMC"], raw_df.loc[mask_no_nulos, "IMC"])


def test_impute_imc_sin_nulos_no_cambia_nada():
    df = pd.DataFrame({"IMC": [20.0, 25.0, 30.0]})
    resultado = preprocessing.impute_imc(df, seed=123)
    pd.testing.assert_frame_equal(df, resultado)


def test_impute_imc_columna_inexistente_lanza(raw_df):
    with pytest.raises(PreprocessingError, match="no existe"):
        preprocessing.impute_imc(raw_df, column="No_Existe")


def test_clean_categorical_strings_normaliza_nulos():
    df = pd.DataFrame({"Estados_civil": ["Si", None, "No"]})
    resultado = preprocessing.clean_categorical_strings(df, columns=["Estados_civil"])
    assert resultado["Estados_civil"].tolist() == ["Si", "", "No"]


def test_preprocess_deja_dataset_sin_nulos_en_imc(raw_df):
    resultado = preprocessing.preprocess(raw_df, imc_seed=123)
    assert resultado["IMC"].isna().sum() == 0
