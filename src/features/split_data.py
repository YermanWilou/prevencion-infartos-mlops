"""src/features/split_data.py — Split train/test y balanceo de clases.

Replica el orden del notebook: primero se separa train/test (sin fuga de
datos, porque el balanceo se aplica DESPUÉS y SOLO sobre el set de
entrenamiento). El método por defecto es undersampling porque es la técnica
que el notebook usa efectivamente para entrenar y comparar sus 5 modelos
finales (X_train_u/y_train_u). Oversampling y SMOTE quedan disponibles como
estrategias configurables: el notebook las calcula y compara, aunque no las
usa para los modelos finales.
"""

from __future__ import annotations

import logging

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

from src.exceptions import FeatureEngineeringError

log = logging.getLogger(__name__)

METODOS_BALANCEO: set[str] = {"undersampling", "oversampling", "smote"}


def split_train_test(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 123,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa el dataset en train/test antes de cualquier balanceo."""
    if target not in df.columns:
        raise FeatureEngineeringError(f"Falta la columna target '{target}'")

    X = df.drop(columns=[target])
    y = df[target]

    estratificar = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=estratificar
    )
    df_train = pd.concat([X_train, y_train], axis=1)
    df_test = pd.concat([X_test, y_test], axis=1)

    log.info(
        "Split train/test: train=%d filas, test=%d filas (test_size=%.2f, stratify=%s)",
        len(df_train),
        len(df_test),
        test_size,
        stratify,
    )
    return df_train, df_test


def _mayoria_minoria(df_train: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    clase_0 = df_train[df_train[target] == 0]
    clase_1 = df_train[df_train[target] == 1]
    if len(clase_0) >= len(clase_1):
        return clase_0, clase_1
    return clase_1, clase_0


def _undersample(df_train: pd.DataFrame, target: str, random_state: int) -> pd.DataFrame:
    mayoria, minoria = _mayoria_minoria(df_train, target)
    mayoria_reducida = mayoria.sample(len(minoria), random_state=random_state)
    return pd.concat([mayoria_reducida, minoria], axis=0)


def _oversample(df_train: pd.DataFrame, target: str, random_state: int) -> pd.DataFrame:
    mayoria, minoria = _mayoria_minoria(df_train, target)
    minoria_ampliada = minoria.sample(len(mayoria), random_state=random_state, replace=True)
    return pd.concat([minoria_ampliada, mayoria], axis=0)


def _smote(
    df_train: pd.DataFrame, target: str, random_state: int, k_neighbors: int
) -> pd.DataFrame:
    X_train = df_train.drop(columns=[target])
    y_train = df_train[target]
    smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state, sampling_strategy="minority")
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return pd.concat([X_res, y_res], axis=1)


def balancear(
    df_train: pd.DataFrame,
    target: str,
    metodo: str = "undersampling",
    random_state: int = 123,
    smote_k_neighbors: int = 3,
) -> pd.DataFrame:
    """Balancea el set de entrenamiento según el método configurado."""
    if metodo not in METODOS_BALANCEO:
        raise FeatureEngineeringError(
            f"Método de balanceo '{metodo}' inválido. Opciones: {sorted(METODOS_BALANCEO)}"
        )
    if target not in df_train.columns:
        raise FeatureEngineeringError(f"Falta la columna target '{target}'")

    log.info("Balanceando clases con método='%s'", metodo)
    if metodo == "undersampling":
        df_balanceado = _undersample(df_train, target, random_state)
    elif metodo == "oversampling":
        df_balanceado = _oversample(df_train, target, random_state)
    else:
        df_balanceado = _smote(df_train, target, random_state, smote_k_neighbors)

    distribucion = df_balanceado[target].value_counts().to_dict()
    log.info("Distribución de clases post-balanceo: %s", distribucion)
    return df_balanceado
