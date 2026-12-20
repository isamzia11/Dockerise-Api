"""Shared test setup (pytest loads this file automatically).

Most tests use FakeTransformerService instead of the real model. It returns
fixed, predictable values, so the tests are fast, deterministic and do not
need to download anything. The real model is tested separately in
test_integration.py.
"""

import os

# Must be set before `app.main` is imported, so the real model is not loaded.
os.environ["LOAD_MODEL_ON_STARTUP"] = "false"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, get_service  # noqa: E402

FAKE_EMBEDDING_DIMENSION = 384


class FakeTransformerService:
    """A stand-in for TransformerService with fixed, predictable output."""

    model_name = "fake-model"

    def tokenize(self, text: str) -> dict:
        # The fake simply splits on spaces; the real service uses AutoTokenizer.
        tokens = text.lower().split()
        token_ids = list(range(1, len(tokens) + 1))
        return {
            "original_text": text,
            "tokens": tokens,
            "token_ids": token_ids,
            "token_count": len(tokens),
        }

    def embed(self, text: str) -> dict:
        embedding = [0.1] * FAKE_EMBEDDING_DIMENSION
        return {
            "text": text,
            "embedding_dimension": len(embedding),
            "embedding": embedding,
        }

    def process(self, text: str) -> dict:
        token_result = self.tokenize(text)
        embedding_result = self.embed(text)
        return {
            "original_text": text,
            "tokens": token_result["tokens"],
            "token_ids": token_result["token_ids"],
            "token_count": token_result["token_count"],
            "embedding_dimension": embedding_result["embedding_dimension"],
            "embedding": embedding_result["embedding"],
        }


def use_fake_service() -> FakeTransformerService:
    return FakeTransformerService()


@pytest.fixture
def client():
    """A test client whose endpoints use the fake service."""
    app.dependency_overrides[get_service] = use_fake_service
    test_client = TestClient(app)
    yield test_client
    app.dependency_overrides.clear()
