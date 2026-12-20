"""Tests for POST /tokenize, including input validation."""

from app.config import MAX_TEXT_LENGTH


def test_tokenize_valid_text(client):
    response = client.post("/tokenize", json={"text": "Transformers are powerful"})

    assert response.status_code == 200
    body = response.json()
    assert body["original_text"] == "Transformers are powerful"
    assert body["tokens"] == ["transformers", "are", "powerful"]
    assert body["token_ids"] == [1, 2, 3]
    assert body["token_count"] == 3


def test_tokenize_rejects_empty_text(client):
    response = client.post("/tokenize", json={"text": ""})

    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "text"


def test_tokenize_rejects_whitespace_only_text(client):
    response = client.post("/tokenize", json={"text": "   \n\t  "})

    assert response.status_code == 422
    message = response.json()["errors"][0]["message"]
    assert "whitespace" in message


def test_tokenize_rejects_oversized_text(client):
    too_long_text = "a" * (MAX_TEXT_LENGTH + 1)

    response = client.post("/tokenize", json={"text": too_long_text})

    assert response.status_code == 422
    message = response.json()["errors"][0]["message"]
    assert str(MAX_TEXT_LENGTH) in message


def test_tokenize_accepts_text_at_maximum_length(client):
    longest_allowed_text = "a" * MAX_TEXT_LENGTH

    response = client.post("/tokenize", json={"text": longest_allowed_text})

    assert response.status_code == 200


def test_tokenize_rejects_non_string_text(client):
    response = client.post("/tokenize", json={"text": 12345})

    assert response.status_code == 422


def test_tokenize_rejects_missing_text_field(client):
    response = client.post("/tokenize", json={"message": "wrong field name"})

    assert response.status_code == 422
    assert response.json()["errors"][0]["message"] == "Field required"


def test_tokenize_rejects_invalid_json(client):
    response = client.post(
        "/tokenize",
        content="this is not json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "body"


def test_tokenize_rejects_get_method(client):
    response = client.get("/tokenize")

    assert response.status_code == 405
