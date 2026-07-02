"""tests/test_split_data.py — Tests de src/features/split_data.py"""

from __future__ import annotations

import pandas as pd
import pytest

from src.exceptions import FeatureEngineeringError
from src.features import split_data


@pytest.fixture
def df_desbalanceado() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature_a": range(100),
            "feature_b": range(100, 200),
            "target": [0] * 90 + [1] * 10,
        }
    )


def test_split_train_test_respeta_proporcion(df_desbalanceado):
    df_train, df_test = split_data.split_train_test(
        df_desbalanceado,
        target="target",
        test_size=0.2,
        random_state=123,
        stratify=True,
    )
    assert len(df_train) == 80
    assert len(df_test) == 20


def test_split_train_test_estratifica(df_desbalanceado):
    df_train, df_test = split_data.split_train_test(
        df_desbalanceado,
        target="target",
        test_size=0.2,
        random_state=123,
        stratify=True,
    )
    assert df_train["target"].mean() == pytest.approx(0.1, abs=0.05)
    assert df_test["target"].mean() == pytest.approx(0.1, abs=0.05)


def test_split_train_test_lanza_si_falta_target(df_desbalanceado):
    with pytest.raises(FeatureEngineeringError, match="target"):
        split_data.split_train_test(df_desbalanceado, target="no_existe")


def test_balancear_undersampling_iguala_clases(df_desbalanceado):
    resultado = split_data.balancear(
        df_desbalanceado, target="target", metodo="undersampling", random_state=123
    )
    conteo = resultado["target"].value_counts()
    assert conteo[0] == conteo[1] == 10


def test_balancear_oversampling_iguala_clases(df_desbalanceado):
    resultado = split_data.balancear(
        df_desbalanceado, target="target", metodo="oversampling", random_state=123
    )
    conteo = resultado["target"].value_counts()
    assert conteo[0] == conteo[1] == 90


def test_balancear_smote_iguala_clases(df_desbalanceado):
    resultado = split_data.balancear(
        df_desbalanceado,
        target="target",
        metodo="smote",
        random_state=123,
        smote_k_neighbors=3,
    )
    conteo = resultado["target"].value_counts()
    assert conteo[0] == conteo[1] == 90


def test_balancear_metodo_invalido_lanza(df_desbalanceado):
    with pytest.raises(FeatureEngineeringError, match="lido"):
        split_data.balancear(df_desbalanceado, target="target", metodo="magia")
