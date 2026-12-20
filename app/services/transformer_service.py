"""Service layer: everything that talks to the pretrained Transformer.

The API endpoints in main.py never use Hugging Face directly. They call the
methods of TransformerService instead, which keeps the endpoints short and
lets the tests replace the real model with a small fake one.
"""

import logging

import torch
from transformers import AutoModel, AutoTokenizer

from app.config import DEVICE, MAX_SEQUENCE_LENGTH, MODEL_NAME

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Raised when the tokenizer or model cannot be loaded."""


class TransformerService:
    """Loads the tokenizer and model once and uses them for every request."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        try:
            # The first call downloads the files from the Hugging Face Hub.
            # Later calls reuse the files stored in the local cache.
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
        except Exception as error:
            raise ModelLoadError(
                f"Could not load model '{model_name}': {error}"
            ) from error

        self.model.to(DEVICE)
        # eval() switches off training-only behaviour such as dropout.
        self.model.eval()

    def tokenize(self, text: str) -> dict:
        """Split text into Transformer tokens and their vocabulary IDs."""
        # add_special_tokens=False leaves out the [CLS] and [SEP] markers so
        # the result only shows the tokens that come from the user's text.
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        return {
            "original_text": text,
            "tokens": tokens,
            "token_ids": token_ids,
            "token_count": len(tokens),
        }

    def embed(self, text: str) -> dict:
        """Turn text into one fixed-size sentence embedding (384 numbers)."""
        encoded_input = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
            return_tensors="pt",
        )
        encoded_input = encoded_input.to(DEVICE)

        # inference_mode() tells PyTorch we are only predicting, not
        # training, so it skips gradient tracking and runs faster.
        with torch.inference_mode():
            model_output = self.model(**encoded_input)

        sentence_embedding = mean_pooling(
            model_output.last_hidden_state, encoded_input["attention_mask"]
        )
        # Scale the vector to length 1, as the original sentence-transformers
        # model does. This makes cosine similarity a simple dot product.
        sentence_embedding = torch.nn.functional.normalize(
            sentence_embedding, p=2, dim=1
        )

        # Convert the PyTorch tensor into a normal Python list for JSON.
        embedding_list = sentence_embedding[0].cpu().tolist()
        return {
            "text": text,
            "embedding_dimension": len(embedding_list),
            "embedding": embedding_list,
        }

    def process(self, text: str) -> dict:
        """Run tokenization and embedding together."""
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


def mean_pooling(
    token_embeddings: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Average the token vectors into a single sentence vector.

    The model returns one 384-number vector per token. To get one vector for
    the whole sentence we take the average, using the attention mask so that
    padding tokens are ignored.
    """
    # Shape the mask like the embeddings: (batch, tokens) -> (batch, tokens, 384)
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed_embeddings = torch.sum(token_embeddings * mask, dim=1)
    token_counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed_embeddings / token_counts


# The single shared service instance. It is created the first time it is
# needed and then reused, so the model is never reloaded for each request.
_transformer_service = None


def get_transformer_service() -> TransformerService:
    """Return the shared TransformerService, loading the model if needed."""
    global _transformer_service
    if _transformer_service is None:
        logger.info("Loading model '%s' ...", MODEL_NAME)
        _transformer_service = TransformerService(MODEL_NAME)
        logger.info("Model '%s' loaded.", MODEL_NAME)
    return _transformer_service


def is_model_loaded() -> bool:
    """Check whether the model is already in memory (without loading it)."""
    return _transformer_service is not None
