"""Response models for search."""

from uuid import UUID

from pydantic import BaseModel, Field

from app.constants import ChunkType, ScoreKind, SearchType
from app.helpers.vector_store_helper import SearchHit


class SearchHitResponse(BaseModel):
    """One chunk found, with where it came from."""

    document_uuid: UUID
    filename: str
    page_start: int | None = Field(description="None for TXT and DOCX")
    page_end: int | None
    chunk_type: ChunkType
    text: str
    score: float


class SearchResponse(BaseModel):
    """The hits, best first, and what their scores mean."""

    type: SearchType
    score_kind: ScoreKind = Field(
        description="bm25: unbounded, compare within one search only; rerank: 0 to 1"
    )
    hits: list[SearchHitResponse]


class AnswerSearchResult(BaseModel):
    """The chunks an answer is built from, and the rephrased search if one ran."""

    hits: list[SearchHit] = Field(description="Best first, scored by the reranker")
    rephrased_query: str | None = Field(
        default=None, description="Set when nothing was found and search ran again"
    )
