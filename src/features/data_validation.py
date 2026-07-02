"""src/features/data_validation.py — Validación de schema del dataset.

No transforma datos: solo verifica que cumplan los supuestos bajo los que se
diseñó el resto del pipeline (las mismas columnas y reglas de negocio
observadas en notebooks/Caso_Prevencion_Infartos.ipynb). Si algo no calza,
falla rápido con un mensaje claro en vez de dejar que aparezca un error
críptico más adelante, en feature engineering o entrenamiento.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.exceptions import DataValidationError

log = logging.getLogger(__name__)

EXPECTED_COLUMNS: list[str] = [
    "ID",
    "Genero",
    "Edad",
    "Flag_hipertension",
    "Flag_problem_cardiaco",
    "Estados_civil",
    "Tipo_trabajo",
    "Zona_residencia",
    "Promedio_nivel_glucosa",
    "IMC",
    "Flag_fumador",
    "Ataque_cardiaco",
]

# Columnas donde el notebook observó nulos y el pipeline los tolera
# explícitamente (IMC se imputa; Flag_fumador queda fuera del modelo final).
COLUMNS_WITH_EXPECTED_NULLS: set[str] = {"IMC", "Flag_fumador"}

TARGET_COL = "Ataque_cardiaco"
ID_COL = "ID"


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Valida el dataset crudo antes de cualquier limpieza o transformación.

    Lanza DataValidationError si falta alguna columna esperada, si el target
    no es binario {0, 1}, o si hay IDs duplicados. Registra un warning (sin
    detener el pipeline) si aparecen nulos en columnas donde no se esperaban.
    """
    log.info("Validando schema del dataset crudo (%d filas, %d columnas)", *df.shape)

    faltantes = set(EXPECTED_COLUMNS) - set(df.columns)
    if faltantes:
        raise DataValidationError(
            f"Faltan columnas esperadas en el dataset crudo: {sorted(faltantes)}"
        )

    valores_target = set(df[TARGET_COL].dropna().unique().tolist())
    if not valores_target.issubset({0, 1}):
        raise DataValidationError(
            f"El target '{TARGET_COL}' debe ser binario (0/1); se encontró: {valores_target}"
        )

    duplicados_id = int(df[ID_COL].duplicated().sum())
    if duplicados_id > 0:
        raise DataValidationError(
            f"Se encontraron {duplicados_id} IDs duplicados en la columna '{ID_COL}'"
        )

    nulos_por_columna = df.isna().sum()
    columnas_con_nulos_inesperados = {
        col: int(nulos_por_columna[col])
        for col in EXPECTED_COLUMNS
        if col not in COLUMNS_WITH_EXPECTED_NULLS and nulos_por_columna.get(col, 0) > 0
    }
    if columnas_con_nulos_inesperados:
        log.warning(
            "Nulos inesperados fuera de %s: %s",
            sorted(COLUMNS_WITH_EXPECTED_NULLS),
            columnas_con_nulos_inesperados,
        )

    log.info("Validación de schema crudo OK")


def validate_model_ready(
    df: pd.DataFrame, model_features: list[str], target: str | None = None
) -> None:
    """Valida que un dataframe transformado esté listo para entrenar o predecir.

    Verifica que existan todas las features de modelado (y el target, si se
    indica) y que no queden nulos en ninguna de esas columnas.
    """
    columnas_requeridas = list(model_features) + ([target] if target else [])
    faltantes = [c for c in columnas_requeridas if c not in df.columns]
    if faltantes:
        raise DataValidationError(f"Faltan columnas requeridas para el modelo: {faltantes}")

    nulos = df[columnas_requeridas].isna().sum()
    con_nulos = {col: int(n) for col, n in nulos.items() if n > 0}
    if con_nulos:
        raise DataValidationError(
            f"El dataset de modelado tiene nulos donde no debería: {con_nulos}"
        )

    log.info("Validación de dataset listo-para-modelo OK (%d filas)", len(df))
