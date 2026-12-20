"""FastAPI application: creates the app and defines the API endpoints.

Run locally with:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    LOAD_MODEL_ON_STARTUP,
    MODEL_NAME,
)
from app.models.schemas import (
    EmbedResponse,
    HealthResponse,
    ProcessResponse,
    RootResponse,
    TextRequest,
    TokenizeResponse,
)
from app.services.transformer_service import (
    ModelLoadError,
    TransformerService,
    get_transformer_service,
    is_model_loaded,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Code that runs once when the server starts (before `yield`)."""
    if LOAD_MODEL_ON_STARTUP:
        try:
            get_transformer_service()
        except ModelLoadError as error:
            # Keep the server running so /health can report the problem.
            # The text endpoints will answer with HTTP 503 until it is fixed.
            logger.error("Model could not be loaded at startup: %s", error)
    yield


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Dependency
# ---------------------------------------------------------------------------


def get_service() -> TransformerService:
    """Give each endpoint the shared Transformer service.

    Endpoints receive the service through FastAPI's `Depends`, so the tests
    can swap in a fake service with `app.dependency_overrides`.
    """
    try:
        return get_transformer_service()
    except ModelLoadError as error:
        logger.error("Model is unavailable: %s", error)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The Transformer model is not available. Please try again later.",
        ) from error


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, error: RequestValidationError):
    """Return short, readable validation messages (HTTP 422)."""
    error_list = []
    for single_error in error.errors():
        # "loc" looks like ("body", "text"); keep the last part as field name.
        # For broken JSON it is ("body", <position>), so we report "body".
        last_location = single_error["loc"][-1]
        if isinstance(last_location, str):
            field_name = last_location
        else:
            field_name = "body"
        message = single_error["msg"].replace("Value error, ", "")
        error_list.append({"field": field_name, "message": message})

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": "Invalid request", "errors": error_list},
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, error: Exception):
    """Hide internal Python errors from API users (HTTP 500)."""
    logger.exception("Unexpected error while handling %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal error occurred while processing the text."},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_model=RootResponse, tags=["Health"])
def read_root():
    """Check that the API is running."""
    return {
        "message": "Transformer Text Processing API is running",
        "status": "healthy",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def read_health():
    """Return health information, including whether the model is loaded."""
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "model_loaded": is_model_loaded(),
    }


@app.post("/tokenize", response_model=TokenizeResponse, tags=["Transformer"])
def tokenize_text(
    request: TextRequest, service: TransformerService = Depends(get_service)
):
    """Split text into tokens using the pretrained Transformer tokenizer."""
    return service.tokenize(request.text)


@app.post("/embed", response_model=EmbedResponse, tags=["Transformer"])
def embed_text(
    request: TextRequest, service: TransformerService = Depends(get_service)
):
    """Convert text into a 384-dimensional sentence embedding."""
    return service.embed(request.text)


@app.post("/process", response_model=ProcessResponse, tags=["Transformer"])
def process_text(
    request: TextRequest, service: TransformerService = Depends(get_service)
):
    """Tokenize the text and create its embedding in one request."""
    return service.process(request.text)
