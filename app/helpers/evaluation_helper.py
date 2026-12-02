"""Retrieval metrics: did a search return the chunks a question needs?

A label is a file plus a phrase from the chunk that answers. Matching on a
phrase instead of a chunk number keeps labels valid when chunking changes.
"""

import re
import unicodedata
from collections.abc import Callable, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from app.constants import EvaluationMessages

#: ``(file, phrase)``: a chunk of ``file`` whose text contains ``phrase`` answers.
Label = tuple[str, str]
#: ``(file, text)`` of one search result.
Result = tuple[str, str]

# PDF text layers mark a word broken over two lines with U+FFFE or a soft hyphen.
_BREAK_MARKS = re.compile("[\ufffe\u00ad]")
_SPACES = re.compile(r"\s+")
_PLAIN = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)


class RetrievalScore(BaseModel):
    """How one search did for one question."""

    model_config = ConfigDict(frozen=True)

    #: A relevant chunk is among the results.
    hit: bool
    #: 1 / rank of the first relevant chunk; 0 when there is none.
    reciprocal_rank: float
    #: Share of the k result places taken by relevant chunks.
    precision: float
    #: Share of the labels found, out of as many as k results can hold.
    recall: float


def normalize_text(text: str) -> str:
    """Lowercase, plain quotes and dashes, one space between words."""
    text = unicodedata.normalize("NFKC", text).translate(_PLAIN)
    return _SPACES.sub(" ", _BREAK_MARKS.sub("", text)).strip().lower()


def matches(label: Label, result: Result) -> bool:
    """The result is from the label's file and contains its phrase."""
    return label[0] == result[0] and normalize_text(label[1]) in normalize_text(
        result[1]
    )


def score_results(
    results: Sequence[Result], labels: Sequence[Label], k: int
) -> RetrievalScore:
    """Score the first ``k`` results, best first, against the labels.

    Recall divides by ``min(k, labels)``: with 7 labels and 5 places, finding 5
    is a perfect score.

    Raises:
        ValueError: No labels; a question without an answer has nothing to score.
    """
    if not labels:
        raise ValueError(EvaluationMessages.NO_LABELS)
    top = results[:k]
    relevant = [any(matches(label, result) for label in labels) for result in top]
    first = next((rank for rank, ok in enumerate(relevant, 1) if ok), None)
    found = sum(1 for label in labels if any(matches(label, r) for r in top))
    return RetrievalScore(
        hit=first is not None,
        reciprocal_rank=1 / first if first else 0.0,
        precision=sum(relevant) / k,
        recall=min(1.0, found / min(k, len(labels))),
    )


def answer_end(
    count_tokens: Callable[[str, str], int], question: str, text: str, phrase: str
) -> int | None:
    """Token at which the phrase ends when the reranker reads question + text.

    Counted on the normalized text, so it can be a few tokens off. None when
    the text does not contain the phrase.
    """
    normalized, wanted = normalize_text(text), normalize_text(phrase)
    start = normalized.find(wanted)
    if start < 0:
        return None
    return count_tokens(question, normalized[: start + len(wanted)])


def nearest_similarity(
    vectors: Sequence[Sequence[float]],
    others: Sequence[Sequence[float]] | None = None,
) -> list[float]:
    """Each vector's cosine similarity to its closest neighbour.

    Neighbours are ``others`` or, without them, the other ``vectors``.
    """
    rows = _unit(vectors)
    if others is None:
        similarity = rows @ rows.T
        np.fill_diagonal(similarity, -np.inf)
    else:
        similarity = rows @ _unit(others).T
    return [float(value) for value in similarity.max(axis=1)]


def _unit(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    """Rows scaled to length 1; a zero row stays zero."""
    matrix = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit: np.ndarray = matrix / np.where(norms == 0, 1.0, norms)
    return unit
