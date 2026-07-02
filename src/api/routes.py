"""src/api/routes.py — Endpoints de la API (separados de la app FastAPI)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from src import config
from src.api.predictor import predictor
from src.api.schemas import HealthResponse, PacienteInput, PrediccionOutput
from src.exceptions import PrevencionInfartosError

log = logging.getLogger(__name__)

router = APIRouter()


@router.get("/", tags=["Info"])
def root() -> dict:
    """Información básica de la API."""
    return {
        "api": config.API_CONFIG["title"],
        "version": config.API_CONFIG["version"],
        "docs": "/docs",
        "health": "/health",
    }


@router.get("/health", response_model=HealthResponse, tags=["Salud"])
def health() -> HealthResponse:
    """Estado de la API y metadatos del modelo cargado."""
    if predictor.modelo is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    return HealthResponse(
        status="ok",
        modelo=type(predictor.modelo).__name__,
        version=config.API_CONFIG["version"],
        recall=float(predictor.metrics.get("recall", 0.0)),
        fuente_modelo=predictor.fuente_modelo,
    )


@router.post("/predict", response_model=PrediccionOutput, tags=["Predicción"])
def predict(paciente: PacienteInput) -> PrediccionOutput:
    """Predice el riesgo de infarto de un asegurado a partir de sus datos clínicos.

    - **score_riesgo**: probabilidad estimada de infarto [0.0 - 1.0]
    - **decision**: RIESGO_ALTO | RIESGO_BAJO, según el umbral configurado
    """
    try:
        resultado = predictor.predecir(paciente.model_dump())
        return PrediccionOutput(**resultado)
    except PrevencionInfartosError as exc:
        log.error("Error de dominio al predecir: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — error no anticipado
        log.error("Error inesperado al predecir: %s", exc)
        raise HTTPException(
            status_code=500, detail="Error interno al generar la predicción"
        ) from exc
