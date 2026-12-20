"""Tests for POST /process and for error handling."""

from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app, get_service
from app.services.transformer_service import ModelLoadError


def test_process_returns_tokens_and_embedding(client):
    text = "Transformers use attention mechanisms"

    response = client.post("/process", json={"text": text})

    assert response.status_code == 200
    body = response.json()
    assert body["original_text"] == text
    assert body["tokens"] == ["transformers", "use", "attention", "mechanisms"]
    assert body["token_count"] == 4
    assert len(body["token_ids"]) == 4
    assert body["embedding_dimension"] == 384
    assert len(body["embedding"]) == 384


def test_process_rejects_whitespace_text(client):
    response = client.post("/process", json={"text": "     "})

    assert response.status_code == 422


def test_model_unavailable_returns_503(monkeypatch):
    """If the model cannot be loaded, the API answers 503, not a crash."""

    def fail_to_load_model():
        raise ModelLoadError("no internet connection")

    monkeypatch.setattr(main_module, "get_transformer_service", fail_to_load_model)
    test_client = TestClient(app)

    response = test_client.post("/process", json={"text": "Hello"})

    assert response.status_code == 503
    assert "not available" in response.json()["detail"]


def test_unexpected_error_is_hidden_from_user():
    """Internal exception details must not be sent back to the user."""

    class BrokenService:
        def process(self, text):
            raise RuntimeError("secret internal details")

    app.dependency_overrides[get_service] = BrokenService
    test_client = TestClient(app, raise_server_exceptions=False)

    response = test_client.post("/process", json={"text": "Hello"})
    app.dependency_overrides.clear()

    assert response.status_code == 500
    assert "secret internal details" not in response.text
