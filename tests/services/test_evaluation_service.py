"""EvaluationService on in-memory Qdrant with the word fakes, so no model loads."""

import logging

import pytest
from qdrant_client import AsyncQdrantClient

from app.clients.qdrant.service import QdrantVectorStore
from app.constants import EVALUATION_USER_UUID, SearchType
from app.helpers import ModelSpec
from app.schemas.request import EvaluationQuestionSet
from app.services import evaluation_service
from app.services.evaluation_service import EvaluationService, _RememberingReranker
from app.settings import get_settings
from tests.fakes import WordDenseEmbedder, WordReranker, WordSparseEmbedder

pytestmark = [
    # In-memory Qdrant ignores payload indexes and warns; the server uses them.
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect"),
]

# Chunking needs a real tokenizer; the word fakes make two-number vectors.
SPEC = ModelSpec(name="BAAI/bge-base-en-v1.5", dimensions=2, max_tokens=512)
LEAVE = ("leave.txt", b"# Leave\n\nStaff get annual leave and a holiday.\n")
PAY = ("pay.txt", b"# Pay\n\nThe salary is paid each month.\n")
DOCUMENTS = [LEAVE, PAY]


def question_set(*questions: dict[str, object]) -> EvaluationQuestionSet:
    return EvaluationQuestionSet.model_validate({"questions": list(questions)})


QUESTIONS = question_set(
    {
        "id": "q1",
        "question": "annual leave holiday",
        "relevant": [{"file": "leave.txt", "contains": "annual leave"}],
    },
    {
        "id": "q2",
        "question": "salary paid month",
        "relevant": [{"file": "pay.txt", "contains": "paid each month"}],
    },
    {"id": "q3", "question": "parking permit"},
)


@pytest.fixture
async def service() -> EvaluationService:
    client = AsyncQdrantClient(location=":memory:")
    return EvaluationService(
        QdrantVectorStore(client, "evaluation_chunks"),
        WordDenseEmbedder(),
        WordSparseEmbedder(),
        WordReranker(),
        SPEC,
    )


async def chunk_count(service: EvaluationService) -> int:
    owner = service.vectors.owner_filter(EVALUATION_USER_UUID)
    return await service.vectors.count(owner)


async def test_indexes_each_document_under_the_evaluation_user(
    service: EvaluationService,
) -> None:
    ids = await service.index(DOCUMENTS)

    assert set(ids) == {"leave.txt", "pay.txt"}
    chunks = await service.vectors.list_chunks(
        service.vectors.owner_filter(EVALUATION_USER_UUID)
    )
    assert {c.payload.filename for c in chunks} == {"leave.txt", "pay.txt"}
    assert await service.vectors.alias_target() == "evaluation_chunks__bge-base-en-v1.5"


async def test_a_second_run_reuses_what_is_indexed(
    service: EvaluationService, caplog: pytest.LogCaptureFixture
) -> None:
    first = await service.index(DOCUMENTS)
    before = await chunk_count(service)

    with caplog.at_level(logging.INFO):
        second = await service.index(DOCUMENTS)

    # The ID comes from the bytes, so the same file is found again.
    assert second == first
    assert await chunk_count(service) == before
    assert "leave.txt already indexed" in caplog.text


async def test_rebuild_indexes_everything_again(
    service: EvaluationService, caplog: pytest.LogCaptureFixture
) -> None:
    await service.index(DOCUMENTS)

    with caplog.at_level(logging.INFO):
        await service.index([LEAVE], rebuild=True)

    assert "indexed leave.txt" in caplog.text
    chunks = await service.vectors.list_chunks(
        service.vectors.owner_filter(EVALUATION_USER_UUID)
    )
    # The rebuild started from an empty collection.
    assert {c.payload.filename for c in chunks} == {"leave.txt"}


async def test_label_for_an_unknown_file_is_an_error(
    service: EvaluationService,
) -> None:
    ids = await service.index(DOCUMENTS)
    questions = question_set(
        {
            "id": "q1",
            "question": "any question",
            "relevant": [{"file": "missing.pdf", "contains": "abc"}],
        }
    )

    with pytest.raises(ValueError, match=r"missing\.pdf"):
        await service.check_labels(questions, ids)


async def test_labels_matching_no_chunk_or_too_many_are_reported(
    service: EvaluationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = await service.index(DOCUMENTS)
    questions = question_set(
        {
            "id": "q1",
            "question": "any question",
            "relevant": [
                {"file": "leave.txt", "contains": "annual leave"},
                {"file": "leave.txt", "contains": "sick leave"},
            ],
        }
    )

    problems = await service.check_labels(questions, ids)
    assert [(p.contains, p.matching_chunks) for p in problems] == [("sick leave", 0)]

    monkeypatch.setattr(evaluation_service, "EVALUATION_LABEL_MAX_MATCHES", 0)
    vague = await service.check_labels(questions, ids)
    assert ("annual leave", 1) in [(p.contains, p.matching_chunks) for p in vague]


async def test_scores_every_search_setup(service: EvaluationService) -> None:
    ids = await service.index(DOCUMENTS)

    scores = await service.evaluate(QUESTIONS, ids)

    assert [(s.mode, s.mmr_lambda) for s in scores] == [
        (SearchType.KEYWORD, None),
        (SearchType.SEMANTIC, 0.7),
        (SearchType.HYBRID, 0.7),
        (SearchType.SEMANTIC, 1.0),
        (SearchType.HYBRID, 1.0),
    ]
    for score in scores:
        # q3 has no answer: it is not scored, only its top score is kept.
        assert score.questions == 2
        assert score.hit_rate == 1.0
        assert score.mrr == 1.0
        assert score.missed == []
        assert score.top_score_unanswerable is not None
    assert scores[0].candidate_recall is None
    assert scores[1].candidate_recall == 1.0


async def test_a_question_whose_answer_is_not_found_is_listed_as_missed(
    service: EvaluationService,
) -> None:
    ids = await service.index(DOCUMENTS)
    # Asks about pay but is labelled with the leave chunk.
    questions = question_set(
        {
            "id": "wrong",
            "question": "salary paid month",
            "relevant": [{"file": "leave.txt", "contains": "annual leave"}],
        }
    )

    keyword = (await service.evaluate(questions, ids))[0]

    assert keyword.hit_rate == 0.0
    assert keyword.missed == ["wrong"]


async def test_the_search_settings_are_restored(service: EvaluationService) -> None:
    ids = await service.index(DOCUMENTS)
    settings = get_settings()
    before = (settings.MMR_LAMBDA, settings.RERANKER_CANDIDATES)

    await service.evaluate(QUESTIONS, ids)
    await service.rerank_depths(QUESTIONS, ids)

    assert before == (settings.MMR_LAMBDA, settings.RERANKER_CANDIDATES)


async def test_scores_hybrid_at_each_rerank_depth(service: EvaluationService) -> None:
    ids = await service.index(DOCUMENTS)

    depths = await service.rerank_depths(QUESTIONS, ids)

    assert [d.candidates for d in depths] == [20, 40, 60]
    for depth in depths:
        assert (depth.hit_rate, depth.missed) == (1.0, [])
        assert depth.rerank_seconds >= 0
    # Each depth costs the same time per pair, so more candidates cost more.
    assert depths[0].rerank_seconds <= depths[2].rerank_seconds


class WordPairTokens:
    """``PairTokens`` that counts words, with a small limit."""

    limit = 6

    def __call__(self, query: str, text: str) -> int:
        return len(query.split()) + len(text.split())


async def test_reports_answers_past_the_reranker_limit(
    service: EvaluationService,
) -> None:
    ids = await service.index(DOCUMENTS)
    questions = question_set(
        {
            "id": "early",
            "question": "any question",
            "relevant": [{"file": "leave.txt", "contains": "staff get"}],
        },
        {
            "id": "late",
            "question": "any question",
            "relevant": [{"file": "leave.txt", "contains": "a holiday"}],
        },
    )

    cutoff = await service.reranker_cutoff(questions, ids, WordPairTokens())

    # "Leave Staff get annual leave and a holiday." is 8 words after 2.
    assert cutoff.answers_cut_off == ["late"]
    assert cutoff.chunks_over_limit == 1
    assert cutoff.latest_answer_end > cutoff.limit


async def test_run_stops_when_a_label_matches_no_chunk(
    service: EvaluationService,
) -> None:
    questions = question_set(
        {
            "id": "q1",
            "question": "any question",
            "relevant": [{"file": "leave.txt", "contains": "sick leave"}],
        }
    )

    with pytest.raises(ValueError, match="1 labels match no chunk"):
        await service.run(DOCUMENTS, questions)


async def test_run_reports_counts_and_the_copy_check(
    service: EvaluationService,
) -> None:
    report = await service.run(DOCUMENTS, QUESTIONS, copy_document="leave.txt")

    assert (report.documents, report.questions, report.unanswerable) == (2, 3, 1)
    assert report.chunks == await chunk_count(service)
    assert [d.candidates for d in report.rerank_depths] == [20, 40, 60]
    # No reranker tokenizer was given.
    assert report.reranker_cutoff is None
    assert report.copy_check is not None
    assert set(report.copy_check.copies) == {"text copy", "text copy with footers"}
    # A copy of the text points the same way as the original.
    assert report.copy_check.copies_caught == 1.0


def test_reranker_scores_each_pair_once() -> None:
    inner = WordReranker()
    reranker = _RememberingReranker(inner)

    first = reranker.rerank("annual leave", ["annual leave", "salary"])
    second = reranker.rerank("annual leave", ["salary", "annual leave", "holiday"])

    assert second[:2] == [first[1], first[0]]
    assert inner.calls == [["annual leave", "salary"], ["holiday"]]


def test_question_ids_must_be_unique() -> None:
    with pytest.raises(ValueError, match="repeated: q1"):
        question_set({"id": "q1", "question": "one"}, {"id": "q1", "question": "two"})
