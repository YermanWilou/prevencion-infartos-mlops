"""src/api/schemas.py — Contratos Pydantic de la API (input/output/health).

El input solo pide las 7 variables clínicas que el modelo realmente
consume (ver params.yaml -> feature_engineering.model_features): Genero,
Zona_residencia y Flag_fumador quedan fuera a propósito porque el notebook
original nunca las usa para entrenar — pedirlas en la API sería sugerir que
influyen en la predicción cuando no es así.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TipoTrabajo = Literal[
    "Emprendedor", "Empresa_privada", "En_gobierno", "Nunca_trabajo", "cuidar_ninos"
]
EstadoCivil = Literal["Si", "No"]


class PacienteInput(BaseModel):
    """Datos clínicos crudos de un asegurado, tal como se registran en la base."""

    Edad: float = Field(..., ge=0, le=120, description="Edad del asegurado, en años")
    Promedio_nivel_glucosa: float = Field(
        ..., gt=0, description="Nivel promedio de glucosa en sangre"
    )
    IMC: float = Field(..., gt=0, description="Índice de masa corporal")
    Estados_civil: EstadoCivil = Field(..., description="Si=casado, No=no casado")
    Tipo_trabajo: TipoTrabajo = Field(..., description="Tipo de trabajo del asegurado")
    Flag_hipertension: Literal[0, 1] = Field(
        ..., description="1=con hipertensión, 0=sin hipertensión"
    )
    Flag_problem_cardiaco: Literal[0, 1] = Field(
        ..., description="1=con problemas cardiacos previos, 0=sin"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "Edad": 61,
                "Promedio_nivel_glucosa": 130.0,
                "IMC": 31.2,
                "Estados_civil": "Si",
                "Tipo_trabajo": "Empresa_privada",
                "Flag_hipertension": 1,
                "Flag_problem_cardiaco": 0,
            }
        }
    }


class PrediccionOutput(BaseModel):
    """Respuesta del clasificador de riesgo de infarto."""

    score_riesgo: float = Field(..., description="Probabilidad estimada de infarto [0-1]")
    decision: Literal["RIESGO_ALTO", "RIESGO_BAJO"]
    umbral_usado: float
    modelo: str


class HealthResponse(BaseModel):
    """Respuesta del endpoint de salud."""

    status: str
    modelo: str
    version: str
    recall: float
    fuente_modelo: Literal["mlflow_registry", "artifacts_local", "sin_cargar"]
