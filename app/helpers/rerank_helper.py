"""Reranker: reads the question and each chunk together and scores the match."""

import math
from collections.abc import Sequence
from functools import cache
from typing import Annotated, Protocol

from fastapi import Depends
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.settings import get_settings


class Reranker(Protocol):
    """Scores chunks against a question. fastembed in the app, a fake in tests."""

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """One score from 0 to 1 per text, in the same order; higher is better."""
        ...


def sigmoid(logit: float) -> float:
    """Squeeze a raw model score into 0..1, so scores read the same for any query."""
    return 1 / (1 + math.exp(-logit))


class FastEmbedReranker:
    """A cross-encoder run by fastembed on ONNX Runtime."""

    def __init__(self, model_name: str, cache_dir: str | None) -> None:
        self._model = TextCrossEncoder(model_name, cache_dir=cache_dir)

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """Sigmoid of the model's raw score for each (query, text) pair."""
        if not texts:
            return []
        logits = self._model.rerank(query, list(texts), batch_size=len(texts))
        return [sigmoid(logit) for logit in logits]


class PairTokens(Protocol):
    """Counts the tokens of a (question, text) pair as the reranker reads it."""

    #: The most tokens the reranker reads; the rest of the text is cut off.
    limit: int

    def __call__(self, query: str, text: str) -> int:
        """Tokens of the pair, special tokens included."""
        ...


class HuggingFacePairTokens:
    """``PairTokens`` with the reranker's own tokenizer."""

    def __init__(self, model_name: str) -> None:
        # Imported here: the API imports this module and must not load PyTorch.
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.limit = int(self._tokenizer.model_max_length)

    def __call__(self, query: str, text: str) -> int:
        """Tokens of the pair, special tokens included."""
        # verbose=False: pairs over the limit are what we count, not an error.
        return len(self._tokenizer(query, text, verbose=False)["input_ids"])


@cache
def get_reranker() -> Reranker:
    """One reranker per process; loading it takes a few seconds."""
    settings = get_settings()
    return FastEmbedReranker(settings.RERANKER_MODEL, settings.EMBEDDING_CACHE_DIR)


RerankerDep = Annotated[Reranker, Depends(get_reranker)]
