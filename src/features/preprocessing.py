"""src/features/preprocessing.py — Carga y limpieza del dataset crudo.

Replica la única imputación real del notebook original: los nulos de IMC se
reemplazan por valores aleatorios uniformes entre (media - std) y
(media + std).

Nota de reproducibilidad: el notebook sembraba la semilla con
`random.seed(123)` y luego llamaba a `np.random.uniform(...)`. Esas dos
funciones usan generadores de números aleatorios independientes, así que
`random.seed(123)` no tenía ningún efecto sobre el resultado — la imputación
original NO era reproducible pese a la intención evidente del autor (usar la
semilla del proyecto, 123). Aquí se corrige ese detalle puntual de
reproducibilidad (se siembra el generador que realmente se usa) sin cambiar
el método de imputación en sí: sigue siendo el mismo muestreo uniforme
alrededor de la media.

Flag_fumador tiene nulos en el dataset crudo, pero el notebook nunca lo usa
como feature — aquí tampoco se imputa: queda fuera del pipeline de modelado
(ver feature_engineering.select_model_dataset).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.exceptions import PreprocessingError

log = logging.getLogger(__name__)


def load_raw_data(path: str, separator: str = ";") -> pd.DataFrame:
    """Carga el CSV crudo de asegurados."""
    log.info("Cargando dataset crudo desde %s", path)
    try:
        df = pd.read_csv(path, sep=separator)
    except FileNotFoundError as exc:
        raise PreprocessingError(f"No se encontró el archivo de datos: {path}") from exc
    except Exception as exc:  # noqa: BLE001 — error de parseo de CSV, no es un caso esperado
        raise PreprocessingError(f"Error leyendo '{path}': {exc}") from exc

    log.info("Dataset cargado: %d filas, %d columnas", *df.shape)
    return df


def impute_imc(df: pd.DataFrame, seed: int = 123, column: str = "IMC") -> pd.DataFrame:
    """Imputa nulos de IMC con muestreo uniforme entre (media - std, media + std).

    Misma técnica que el notebook original; a diferencia de este, usa un
    generador de números aleatorios sembrado explícitamente para que el
    resultado sea reproducible.
    """
    if column not in df.columns:
        raise PreprocessingError(f"La columna '{column}' no existe en el dataset")

    df = df.copy()
    n_nulos = int(df[column].isna().sum())
    if n_nulos == 0:
        log.info("Sin nulos en '%s'; no se imputa nada", column)
        return df

    media = df[column].mean()
    std = df[column].std()
    log.info(
        "Imputando %d nulos en '%s' con uniforme(%.3f, %.3f), seed=%d",
        n_nulos,
        column,
        media - std,
        media + std,
        seed,
    )

    rng = np.random.default_rng(seed)
    valores_imputados = rng.uniform(media - std, media + std, size=n_nulos)
    df.loc[df[column].isna(), column] = valores_imputados
    return df


def clean_categorical_strings(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Normaliza nulos a cadena vacía en columnas categóricas.

    El notebook mapea explícitamente la cadena vacía ('') como categoría
    válida en Estados_civil y Tipo_trabajo; esta función asegura que un
    eventual NaN no rompa ese mapeo.
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            raise PreprocessingError(f"La columna '{col}' no existe en el dataset")
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def preprocess(df: pd.DataFrame, imc_seed: int = 123) -> pd.DataFrame:
    """Aplica la limpieza completa: imputación de IMC + normalización categórica."""
    log.info("Iniciando preprocesamiento")
    df = impute_imc(df, seed=imc_seed)
    df = clean_categorical_strings(df, columns=["Estados_civil", "Tipo_trabajo"])
    log.info("Preprocesamiento completado")
    return df
