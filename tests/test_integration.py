"""Integration tests that use the real pretrained model.

The first run downloads the model (about 90 MB) into the Hugging Face cache.
If the model cannot be loaded (for example, there is no internet), these
tests are skipped instead of failing.

Run only these tests with:   pytest -m integration
Skip them with:              pytest -m "not integration"
"""

import pytest
import torch
from fastapi.testclient import TestClient

from app.main import app
from app.services.transformer_service import (
    ModelLoadError,
    get_transformer_service,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def real_client():
    try:
        get_transformer_service()
    except ModelLoadError as error:
        pytest.skip(f"Pretrained model is not available: {error}")
    app.dependency_overrides.clear()
    return TestClient(app)


def test_real_tokenizer_output(real_client):
    response = real_client.post(
        "/tokenize", json={"text": "Transformers are powerful deep learning models"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["tokens"] == [
        "transformers",
        "are",
        "powerful",
        "deep",
        "learning",
        "models",
    ]
    assert body["token_count"] == 6
    assert len(body["token_ids"]) == 6


def test_real_tokenizer_uses_subwords(real_client):
    response = real_client.post("/tokenize", json={"text": "Tokenization"})

    assert response.json()["tokens"] == ["token", "##ization"]


def test_real_embedding_has_384_dimensions_and_unit_length(real_client):
    response = real_client.post("/embed", json={"text": "AI is transforming health"})

    body = response.json()
    assert body["embedding_dimension"] == 384
    assert len(body["embedding"]) == 384
    vector_length = torch.tensor(body["embedding"]).norm().item()
    assert vector_length == pytest.approx(1.0, abs=1e-4)


def test_real_embedding_is_deterministic(real_client):
    first = real_client.post("/embed", json={"text": "Same input"}).json()
    second = real_client.post("/embed", json={"text": "Same input"}).json()

    assert first["embedding"] == pytest.approx(second["embedding"])


def test_similar_sentences_have_similar_embeddings(real_client):
    def get_vector(text):
        response = real_client.post("/embed", json={"text": text})
        return torch.tensor(response.json()["embedding"])

    cat_sentence = get_vector("A cat is sitting on the mat")
    kitten_sentence = get_vector("A kitten rests on a rug")
    finance_sentence = get_vector("The stock market fell sharply today")

    # Vectors are normalized, so the dot product is the cosine similarity.
    similar_score = torch.dot(cat_sentence, kitten_sentence).item()
    different_score = torch.dot(cat_sentence, finance_sentence).item()
    assert similar_score > different_score


def test_real_process_endpoint(real_client):
    response = real_client.post(
        "/process", json={"text": "Transformers use attention mechanisms"}
    )

    body = response.json()
    assert response.status_code == 200
    assert body["token_count"] == len(body["tokens"])
    assert body["embedding_dimension"] == 384
