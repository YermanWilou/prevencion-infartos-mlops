"""tests/smoke/test_smoke_api.py — Smoke tests de la API ya entrenada.

A diferencia de los tests unitarios, estos usan el modelo real persistido
por el pipeline (`python main.py train` o `dvc repro`) y levantan la
aplicación FastAPI completa (incluyendo su lifespan) con TestClient. Se
saltan automáticamente si el modelo todavía no fue entrenado, siguiendo el
mismo patrón de smoke tests visto en las unidades del curso.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src import config

pytestmark = pytest.mark.skipif(
    not config.MODEL_PATH.exists(),
    reason="No hay un modelo entrenado; corre `python main.py train` o `dvc repro` primero",
)


@pytest.fixture(scope="module")
def client():
    from src.api.app import app

    with TestClient(app) as test_client:
        yield test_client


def test_root_responde(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "api" in resp.json()


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert 0 <= data["recall"] <= 1


def test_predict_riesgo_devuelve_prediccion_valida(client):
    payload = {
        "Edad": 61,
        "Promedio_nivel_glucosa": 200.0,
        "IMC": 35.0,
        "Estados_civil": "Si",
        "Tipo_trabajo": "Empresa_privada",
        "Flag_hipertension": 1,
        "Flag_problem_cardiaco": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "score_riesgo" in data
    assert data["decision"] in ["RIESGO_ALTO", "RIESGO_BAJO"]
    assert 0.0 <= data["score_riesgo"] <= 1.0


def test_predict_valor_invalido_retorna_422(client):
    payload = {
        "Edad": 61,
        "Promedio_nivel_glucosa": 200.0,
        "IMC": 35.0,
        "Estados_civil": "Casado",
        "Tipo_trabajo": "Empresa_privada",
        "Flag_hipertension": 1,
        "Flag_problem_cardiaco": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_es_determinista(client):
    payload = {
        "Edad": 45,
        "Promedio_nivel_glucosa": 100.0,
        "IMC": 25.0,
        "Estados_civil": "No",
        "Tipo_trabajo": "Emprendedor",
        "Flag_hipertension": 0,
        "Flag_problem_cardiaco": 0,
    }
    r1 = client.post("/predict", json=payload).json()
    r2 = client.post("/predict", json=payload).json()
    assert r1["score_riesgo"] == r2["score_riesgo"]
