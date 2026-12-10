"""Tests for the FastAPI endpoints /health and /predict."""

import joblib
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.train import train_model
from data.generate_data import make_data


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API client with a freshly trained model."""
    model_path = tmp_path / "model.joblib"
    joblib.dump(train_model(make_data(800, 1, "train_A")), model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as c:  # "with" runs the startup code that loads the model
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        yield c


def test_health_with_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_health_without_model(client_without_model):
    response = client_without_model.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


def test_predict_positive_class(client):
    response = client.post("/predict", json={"x1": 1.5, "x2": 1.2})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 1
    assert 0.5 < body["probability"] <= 1.0


def test_predict_negative_class(client):
    response = client.post("/predict", json={"x1": -1.0, "x2": -0.8})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 0
    assert 0.0 <= body["probability"] < 0.5


def test_predict_rejects_invalid_input(client):
    response = client.post("/predict", json={"x1": "abc"})
    assert response.status_code == 422


def test_predict_without_model_returns_503(client_without_model):
    response = client_without_model.post("/predict", json={"x1": 1.0, "x2": 1.0})
    assert response.status_code == 503
