"""Pydantic models that describe the API's requests and responses.

FastAPI uses these classes to:
1. validate incoming JSON (wrong data is rejected with HTTP 422), and
2. document the API automatically at /docs.
"""

from pydantic import BaseModel, Field, field_validator

from app.config import MAX_TEXT_LENGTH


class TextRequest(BaseModel):
    """Request body used by /tokenize, /embed and /process."""

    text: str = Field(
        ...,
        strict=True,  # only accept real strings, e.g. 123 is rejected
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description=f"Input text (1 to {MAX_TEXT_LENGTH} characters).",
        examples=["Transformers are powerful deep learning models"],
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """Reject text that contains only spaces, tabs or new lines."""
        if value.strip() == "":
            raise ValueError("Text must not be empty or contain only whitespace.")
        return value


class RootResponse(BaseModel):
    message: str
    status: str


class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool


class TokenizeResponse(BaseModel):
    original_text: str
    tokens: list[str]
    token_ids: list[int]
    token_count: int


class EmbedResponse(BaseModel):
    text: str
    embedding_dimension: int
    embedding: list[float]


class ProcessResponse(BaseModel):
    original_text: str
    tokens: list[str]
    token_ids: list[int]
    token_count: int
    embedding_dimension: int
    embedding: list[float]
