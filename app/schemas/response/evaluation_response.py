"""What the retrieval evaluation measured, for the script to print."""

from pydantic import BaseModel

from app.constants import SearchType


class LabelProblem(BaseModel):
    """A label that matches no chunk (an error) or many (too vague)."""

    question_id: str
    file: str
    contains: str
    matching_chunks: int


class ModeScores(BaseModel):
    """Averages over the questions for one search setup."""

    mode: SearchType
    #: None for keyword search, which has no MMR.
    mmr_lambda: float | None
    #: Questions that have an answer; only these are scored.
    questions: int
    hit_rate: float
    mrr: float
    precision: float
    recall: float
    #: Recall of everything Qdrant fetched, before MMR and the reranker cut it
    #: to k. None for keyword search, which returns k directly.
    candidate_recall: float | None
    #: Mean score of the first result, for questions with and without an
    #: answer: a gap between them is what "nothing found" can be based on.
    top_score_answerable: float
    top_score_unanswerable: float | None
    #: Questions with no relevant chunk in the results.
    missed: list[str]


class DepthScores(BaseModel):
    """Hybrid search scores when the reranker reads this many candidates."""

    candidates: int
    hit_rate: float
    mrr: float
    recall: float
    missed: list[str]
    #: Reranker time per question: candidates x the measured time per pair.
    rerank_seconds: float


class RerankerCutoff(BaseModel):
    """Whether answers sit past the reranker's token limit, where it stops reading."""

    limit: int
    #: Chunks longer than the limit even before a question goes in front.
    chunks_over_limit: int
    #: Answer labels whose phrase ends past the limit in every chunk it is in.
    answers_cut_off: list[str]
    #: Where the latest-ending answer phrase ends, in reranker tokens.
    latest_answer_end: int


class SimilaritySpread(BaseModel):
    """How a set of similarities is spread."""

    count: int
    lowest: float
    p5: float
    median: float
    p95: float
    highest: float


class CopyCheck(BaseModel):
    """Real copies against different chunks, compared with the copy cut-off."""

    document: str
    threshold: float
    #: Each chunk of a copy vs its closest chunk in the original.
    copies: dict[str, SimilaritySpread]
    #: Each chunk vs its closest other chunk across all documents.
    different: SimilaritySpread
    #: Share of copy chunks at or above the cut-off (should be near 1).
    copies_caught: float
    #: Share of chunks whose closest other chunk is at or above the cut-off
    #: (should be near 0): MMR would wrongly skip them as copies.
    different_blocked: float


class EvaluationReport(BaseModel):
    """Everything one run measured."""

    documents: int
    chunks: int
    questions: int
    unanswerable: int
    k: int
    modes: list[ModeScores]
    rerank_depths: list[DepthScores]
    #: None when no reranker tokenizer was given.
    reranker_cutoff: RerankerCutoff | None
    copy_check: CopyCheck | None
