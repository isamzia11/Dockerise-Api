"""Application settings.

All configuration lives here so it is kept separate from the application
logic. Each value can be overridden with an environment variable, which is
how Docker and Docker Compose pass settings into the container.
"""

import os

# General information shown in the API documentation (/docs).
APP_NAME = "Transformer Text Processing API"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "A beginner-friendly REST API that tokenizes text and creates sentence "
    "embeddings with a pretrained Transformer model."
)

# The pretrained Hugging Face model used for both tokenization and embeddings.
MODEL_NAME = os.getenv("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# all-MiniLM-L6-v2 produces vectors with 384 numbers.
EMBEDDING_DIMENSION = 384

# The model was trained on sequences of at most 256 tokens, so longer inputs
# are truncated before they are passed to the model.
MAX_SEQUENCE_LENGTH = 256

# Maximum number of characters accepted in a request.
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "2000"))

# Run on the CPU so the project works on any computer (no GPU required).
DEVICE = "cpu"

# Load the model when the application starts. Tests switch this off so that
# they can use a small fake service instead of downloading the real model.
LOAD_MODEL_ON_STARTUP = os.getenv("LOAD_MODEL_ON_STARTUP", "true").lower() == "true"
