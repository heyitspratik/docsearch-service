"""Search quality with the real models, on a few hand-written chunks.

Slow: loads the dense, BM25 and reranker models (downloaded on first run).
Run with ``pytest -m slow``; the default run skips it.
"""

from collections.abc import Iterator
from typing import cast
from uuid import UUID, uuid5

import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.qdrant.service import QdrantVectorStore
from app.clients.redis.service import RedisCache
from app.constants import ChunkType, SearchType
from app.helpers import get_model_spec
from app.helpers.embedding_helper import FastEmbedDense, FastEmbedSparse
from app.helpers.evaluation_helper import nearest_similarity
from app.helpers.rerank_helper import FastEmbedReranker
from app.helpers.vector_store_helper import ChunkPayload, ChunkPoint, point_id
from app.services.search_service import SearchService
from app.settings import get_settings

pytestmark = [
    pytest.mark.slow,
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]

USER = "user-1"
NAMESPACE = UUID("2b0f7c1e-8a4d-4c3b-9e6f-5d1a2c3b4e5f")
CHUNKS = {
    "carry-over": (
        "Unused vacation: employees may carry over up to 40 hours of unused "
        "vacation into the next calendar year. Any balance above 40 hours is "
        "forfeited on January 1."
    ),
    "sick-leave": (
        "Sick leave accrues at 3.7 hours per pay period and may be used for the "
        "employee's own illness or to care for a sick family member."
    ),
    "mileage": (
        "Employees who drive a personal vehicle on approved business travel are "
        "reimbursed for mileage at the IRS standard rate."
    ),
    "per-diem": (
        "Meals during overnight travel are covered by a daily per diem; receipts "
        "are not required for per diem amounts."
    ),
    "passwords": (
        "Passwords must be at least 12 characters long and must be changed every "
        "90 days. The last five passwords cannot be reused."
    ),
    "deductible": (
        "The PPO plan has an annual deductible of $1,500 for an individual and "
        "$3,000 for a family."
    ),
    "harassment": (
        "Any employee who experiences or witnesses harassment should report it "
        "to their supervisor or to Human Resources."
    ),
}


class Models:
    """The three real models, loaded once for the module."""

    def __init__(self) -> None:
        settings = get_settings()
        self.spec = get_model_spec(settings.EMBEDDING_DENSE_MODEL)
        self.dense = FastEmbedDense(self.spec, None, settings.EMBEDDING_BATCH_SIZE)
        self.sparse = FastEmbedSparse(
            settings.EMBEDDING_SPARSE_MODEL,
            settings.EMBEDDING_BM25_LANGUAGE,
            None,
            settings.EMBEDDING_BATCH_SIZE,
        )
        self.reranker = FastEmbedReranker(settings.RERANKER_MODEL, None)
        texts = list(CHUNKS.values())
        self.dense_vectors = self.dense.embed_passages(texts)
        self.sparse_vectors = self.sparse.embed_passages(texts)


@pytest.fixture(scope="module")
def models() -> Iterator[Models]:
    yield Models()


def document_of(name: str) -> UUID:
    return uuid5(NAMESPACE, name)


@pytest.fixture
async def search(models: Models) -> SearchService:
    vectors = QdrantVectorStore(AsyncQdrantClient(location=":memory:"), "chunks")
    await vectors.ensure_collection(models.spec)
    await vectors.upsert(
        [
            ChunkPoint(
                id=point_id(document_of(name), 0),
                dense=dense,
                sparse=sparse,
                payload=ChunkPayload(
                    user_uuid=USER,
                    document_id=str(document_of(name)),
                    filename=f"{name}.pdf",
                    chunk_index=0,
                    page_start=1,
                    page_end=1,
                    chunk_type=ChunkType.TEXT,
                    text=text,
                    embedding_model=models.spec.name,
                ),
            )
            for (name, text), dense, sparse in zip(
                CHUNKS.items(), models.dense_vectors, models.sparse_vectors, strict=True
            )
        ]
    )
    return SearchService(
        cast(AsyncSession, None),
        models.dense,
        models.sparse,
        models.reranker,
        vectors,
        RedisCache(None),
    )


async def best(search: SearchService, query: str, mode: SearchType) -> str:
    """The file of the first result."""
    ready = [document_of(name) for name in CHUNKS]
    hits = await search.retrieve(USER, query, query.lower(), mode, ready)
    return hits[0].payload.filename


@pytest.mark.parametrize("mode", [SearchType.SEMANTIC, SearchType.HYBRID])
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # No word in common with the answer: only meaning can find it.
        ("How much time off can I take into next year?", "carry-over.pdf"),
        ("Who pays for gas when I use my own car for work?", "mileage.pdf"),
        ("What do I pay before insurance starts covering costs?", "deductible.pdf"),
    ],
)
async def test_meaning_finds_the_answer_in_other_words(
    search: SearchService, question: str, expected: str, mode: SearchType
) -> None:
    assert await best(search, question, mode) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("password 12 characters", "passwords.pdf"),
        ("per diem receipts", "per-diem.pdf"),
    ],
)
async def test_keywords_find_the_chunk_with_those_words(
    search: SearchService, question: str, expected: str
) -> None:
    assert await best(search, question, SearchType.KEYWORD) == expected


def test_copy_cut_off_separates_copies_from_different_chunks(models: Models) -> None:
    threshold = get_settings().MMR_DUPLICATE_SIMILARITY
    original = CHUNKS["carry-over"]
    copies = [
        original + "\n\nCity of Example - Employee Handbook - Page 12",
        original.lower(),
        original.replace(". ", ".\n"),
    ]
    others = [text for name, text in CHUNKS.items() if name != "carry-over"]
    original_vector = models.dense.embed_passages([original])

    copy_similarity = nearest_similarity(
        models.dense.embed_passages(copies), original_vector
    )
    other_similarity = nearest_similarity(
        models.dense.embed_passages(others), original_vector
    )

    assert min(copy_similarity) >= threshold
    # Sick leave is also about time off, yet it is not a copy.
    assert max(other_similarity) < threshold
