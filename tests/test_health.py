"""Tests for GET / and GET /health."""

from app.config import MODEL_NAME


def test_root_returns_running_message(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Transformer Text Processing API is running",
        "status": "healthy",
    }


def test_health_returns_model_name(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model"] == MODEL_NAME
    assert isinstance(body["model_loaded"], bool)


def test_docs_page_is_available(client):
    response = client.get("/docs")

    assert response.status_code == 200


def test_unknown_route_returns_404(client):
    response = client.get("/does-not-exist")

    assert response.status_code == 404
