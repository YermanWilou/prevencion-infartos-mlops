"""src/features/feature_engineering.py — Ingeniería de variables manual.

Replica exactamente las reglas de bucketing y los mapeos categóricos del
notebook original (ver params.yaml -> feature_engineering). Las reglas de
Edad se aplican EN ORDEN y, tal como ocurre con las asignaciones `.loc`
secuenciales del notebook, una regla posterior puede sobreescribir el
resultado de una anterior para el mismo rango (los tramos 12-18 y 14-26 se
solapan en 14-18; el valor final para esas edades es el de la última regla
evaluada, "Joven"). Este comportamiento se preserva intencionalmente: el
objetivo de este proyecto es llevar el notebook a producción, no corregir su
lógica de negocio.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.exceptions import FeatureEngineeringError

log = logging.getLogger(__name__)


def _apply_bins(series: pd.Series, bins: list[dict[str, Any]], default: int = 0) -> pd.Series:
    """Aplica una lista de reglas de bucketing en orden (la última que matchea gana).

    Cada regla es un dict con `code` y alguna de estas combinaciones de llaves:
    - `max_exclusive`: series < max_exclusive
    - `min` + `max`: min <= series <= max
    - `min_inclusive`: series >= min_inclusive
    """
    encoded = pd.Series(default, index=series.index, dtype="int64")
    for regla in bins:
        if "max_exclusive" in regla:
            mask = series < regla["max_exclusive"]
        elif "min_inclusive" in regla:
            mask = series >= regla["min_inclusive"]
        elif "min" in regla and "max" in regla:
            mask = (series >= regla["min"]) & (series <= regla["max"])
        else:
            raise FeatureEngineeringError(f"Regla de bucketing inválida: {regla}")
        encoded.loc[mask] = regla["code"]
    return encoded


def encode_edad(df: pd.DataFrame, bins: list[dict[str, Any]]) -> pd.Series:
    """Bucketiza Edad en 6 tramos etarios (Edad_Encoded)."""
    if "Edad" not in df.columns:
        raise FeatureEngineeringError("Falta la columna 'Edad'")
    return _apply_bins(df["Edad"], bins)


def encode_glucosa(df: pd.DataFrame, bins: list[dict[str, Any]]) -> pd.Series:
    """Bucketiza Promedio_nivel_glucosa en Normal/Prediabetes/Diabetes (Gluocosa_Encoded)."""
    if "Promedio_nivel_glucosa" not in df.columns:
        raise FeatureEngineeringError("Falta la columna 'Promedio_nivel_glucosa'")
    return _apply_bins(df["Promedio_nivel_glucosa"], bins)


def encode_imc(df: pd.DataFrame, bins: list[dict[str, Any]]) -> pd.Series:
    """Bucketiza IMC en Bajo peso/Saludable/Sobrepeso/Obesidad (IMC_Encoded)."""
    if "IMC" not in df.columns:
        raise FeatureEngineeringError("Falta la columna 'IMC'")
    return _apply_bins(df["IMC"], bins)


def encode_estado_civil(df: pd.DataFrame, mapping: dict[str, int]) -> pd.Series:
    """Mapea Estados_civil a Estado_Encoded según el diccionario configurado."""
    if "Estados_civil" not in df.columns:
        raise FeatureEngineeringError("Falta la columna 'Estados_civil'")
    encoded = df["Estados_civil"].map(mapping)
    if encoded.isna().any():
        valores_no_mapeados = sorted(df.loc[encoded.isna(), "Estados_civil"].unique().tolist())
        raise FeatureEngineeringError(
            f"Valores de 'Estados_civil' sin mapeo definido: {valores_no_mapeados}"
        )
    return encoded.astype("int64")


def encode_tipo_trabajo(df: pd.DataFrame, mapping: dict[str, int]) -> pd.Series:
    """Mapea Tipo_trabajo a TipoTrabajo_Encoded según el diccionario configurado."""
    if "Tipo_trabajo" not in df.columns:
        raise FeatureEngineeringError("Falta la columna 'Tipo_trabajo'")
    encoded = df["Tipo_trabajo"].map(mapping)
    if encoded.isna().any():
        valores_no_mapeados = sorted(df.loc[encoded.isna(), "Tipo_trabajo"].unique().tolist())
        raise FeatureEngineeringError(
            f"Valores de 'Tipo_trabajo' sin mapeo definido: {valores_no_mapeados}"
        )
    return encoded.astype("int64")


def engineer_features(df: pd.DataFrame, fe_params: dict[str, Any]) -> pd.DataFrame:
    """Genera todas las variables encoded a partir del dataset ya limpio."""
    log.info("Generando features (bucketing numérico + encoding categórico)")
    df = df.copy()

    df["Edad_Encoded"] = encode_edad(df, fe_params["edad_bins"])
    df["Gluocosa_Encoded"] = encode_glucosa(df, fe_params["glucosa_bins"])
    df["IMC_Encoded"] = encode_imc(df, fe_params["imc_bins"])
    df["Estado_Encoded"] = encode_estado_civil(df, fe_params["estado_civil_map"])
    df["TipoTrabajo_Encoded"] = encode_tipo_trabajo(df, fe_params["tipo_trabajo_map"])

    log.info(
        "Features generadas: Edad_Encoded, Gluocosa_Encoded, IMC_Encoded, "
        "Estado_Encoded, TipoTrabajo_Encoded"
    )
    return df


def select_model_dataset(
    df: pd.DataFrame, model_features: list[str], target: str | None = None
) -> pd.DataFrame:
    """Filtra el dataframe al set exacto de columnas usado por el modelo.

    Replica el `df_encoded` del notebook: solo las 7 features finales (y el
    target, si se indica). Si `target` es None (caso de inferencia sin
    etiqueta) se devuelven únicamente las features.
    """
    columnas = list(model_features) + ([target] if target else [])
    faltantes = [c for c in columnas if c not in df.columns]
    if faltantes:
        raise FeatureEngineeringError(
            f"Faltan columnas para armar el dataset de modelo: {faltantes}"
        )
    return df[columnas].copy()
