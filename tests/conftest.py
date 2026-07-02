"""tests/conftest.py — Fixtures compartidas para toda la suite de tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_COLUMNS_SAMPLE: dict = {
    "ID": [1, 2, 3, 4, 5, 6, 7, 8],
    "Genero": [
        "Hombre",
        "Mujer",
        "Hombre",
        "Mujer",
        "Hombre",
        "Mujer",
        "Hombre",
        "Mujer",
    ],
    "Edad": [3, 8, 16, 24, 45, 61, 70, 2],
    "Flag_hipertension": [0, 0, 0, 1, 1, 1, 1, 0],
    "Flag_problem_cardiaco": [0, 0, 0, 0, 1, 1, 0, 0],
    "Estados_civil": ["No", "No", "No", "Si", "Si", "Si", "Si", "No"],
    "Tipo_trabajo": [
        "cuidar_ninos",
        "Nunca_trabajo",
        "Empresa_privada",
        "Empresa_privada",
        "Emprendedor",
        "En_gobierno",
        "Empresa_privada",
        "cuidar_ninos",
    ],
    "Zona_residencia": [
        "Urbano",
        "Rural",
        "Urbano",
        "Urbano",
        "Rural",
        "Urbano",
        "Rural",
        "Urbano",
    ],
    "Promedio_nivel_glucosa": [80.0, 95.0, 110.0, 130.0, 200.0, 145.0, 90.0, 70.0],
    "IMC": [18.0, 22.5, None, 27.0, 31.0, None, 24.0, 19.5],
    "Flag_fumador": [
        "Nunca_fuma",
        None,
        "fuma",
        "Antes_fumaba",
        "fuma",
        "Nunca_fuma",
        None,
        "Nunca_fuma",
    ],
    "Ataque_cardiaco": [0, 0, 0, 0, 1, 1, 0, 0],
}


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Dataset crudo sintético con la misma estructura y reglas de negocio que el real
    (incluye nulos en IMC y Flag_fumador, ambas clases del target, y valores en todas
    las categorías usadas por los mapeos de feature engineering).
    """
    return pd.DataFrame(RAW_COLUMNS_SAMPLE)


@pytest.fixture
def fe_params() -> dict:
    """Sección feature_engineering de params.yaml (fuente única de verdad, sin duplicar)."""
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return params["feature_engineering"]
