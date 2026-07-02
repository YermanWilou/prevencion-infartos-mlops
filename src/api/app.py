"""src/api/app.py — Aplicación FastAPI: instancia, lifespan y montaje de rutas."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src import config
from src.api.predictor import predictor
from src.api.routes import router

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo una sola vez al arrancar la API."""
    config.setup_logging()
    log.info("Iniciando API: %s", config.API_CONFIG["title"])
    predictor.cargar()
    yield
    log.info("Cerrando API")


app = FastAPI(
    title=config.API_CONFIG["title"],
    description=config.API_CONFIG["description"],
    version=config.API_CONFIG["version"],
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
