"""src/exceptions.py — Jerarquía de excepciones personalizadas del proyecto.

Todas las excepciones de dominio heredan de PrevencionInfartosError para que
el código que orquesta el pipeline (main.py, api, tests) pueda capturar por
categoría en vez de depender de excepciones genéricas de Python.
"""

from __future__ import annotations


class PrevencionInfartosError(Exception):
    """Excepción base de todo el proyecto."""


class DataValidationError(PrevencionInfartosError):
    """El dataset no cumple el schema o las reglas de negocio esperadas."""


class PreprocessingError(PrevencionInfartosError):
    """Fallo durante la limpieza o imputación de datos."""


class FeatureEngineeringError(PrevencionInfartosError):
    """Fallo durante la generación o el mapeo de features."""


class ModelTrainingError(PrevencionInfartosError):
    """Fallo durante el entrenamiento o la selección de un modelo."""


class ModelNotFoundError(PrevencionInfartosError):
    """No se encontró un modelo entrenado/persistido donde se esperaba."""


class QualityGateError(PrevencionInfartosError):
    """El modelo no superó el umbral mínimo de calidad (quality gate)."""
