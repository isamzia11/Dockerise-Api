"""Tests for POST /embed and the mean pooling helper."""

import torch

from app.services.transformer_service import mean_pooling


def test_embed_valid_text(client):
    text = "Artificial intelligence is transforming healthcare"

    response = client.post("/embed", json={"text": text})

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == text
    assert isinstance(body["embedding"], list)


def test_embed_has_384_dimensions(client):
    response = client.post("/embed", json={"text": "Hello world"})

    body = response.json()
    assert body["embedding_dimension"] == 384
    assert len(body["embedding"]) == 384


def test_embed_values_are_numbers(client):
    response = client.post("/embed", json={"text": "Hello world"})

    for value in response.json()["embedding"]:
        assert isinstance(value, float)


def test_embed_rejects_empty_text(client):
    response = client.post("/embed", json={"text": ""})

    assert response.status_code == 422


def test_mean_pooling_ignores_padding_tokens():
    # One sentence with 3 token positions and 2 numbers per token.
    # The last position is padding (mask = 0) and must be ignored.
    token_embeddings = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    attention_mask = torch.tensor([[1, 1, 0]])

    sentence_embedding = mean_pooling(token_embeddings, attention_mask)

    expected = torch.tensor([[2.0, 3.0]])
    assert torch.allclose(sentence_embedding, expected)
