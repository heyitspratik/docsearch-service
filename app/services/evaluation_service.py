"""Retrieval evaluation: index the documents, ask labelled questions, score."""

import asyncio
import hashlib
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any, cast
from uuid import UUID, uuid5

import numpy as np
from docling_core.types.doc.document import DoclingDocument
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.qdrant.service import QdrantVectorStore
from app.clients.redis.service import RedisCache
from app.constants import (
    EVALUATION_LABEL_MAX_MATCHES,
    EVALUATION_MMR_LAMBDAS,
    EVALUATION_NAMESPACE,
    EVALUATION_RERANK_DEPTHS,
    EVALUATION_USER_UUID,
    EvaluationMessages,
    SearchType,
)
from app.helpers.cache_helper import normalize_query
from app.helpers.chunking_helper import chunk_document
from app.helpers.embedding_helper import DenseEmbedder, SparseEmbedder
from app.helpers.evaluation_helper import (
    Label,
    Result,
    RetrievalScore,
    answer_end,
    nearest_similarity,
    normalize_text,
    score_results,
)
from app.helpers.extraction_helper import extract
from app.helpers.model_spec_helper import ModelSpec
from app.helpers.rerank_helper import PairTokens, Reranker
from app.helpers.vector_store_helper import SearchHit, collection_name
from app.log import get_logger
from app.schemas.request import EvaluationQuestion, EvaluationQuestionSet
from app.schemas.response import (
    CopyCheck,
    DepthScores,
    EvaluationReport,
    LabelProblem,
    ModeScores,
    RerankerCutoff,
    SimilaritySpread,
)
from app.services.ingestion_service import IngestionService
from app.services.search_service import SearchService
from app.settings import get_settings

logger = get_logger(__name__)

#: A footer line goes in after this many paragraphs of the footer copy.
_FOOTER_EVERY = 8


class EvaluationService:
    """Measures how well search finds the labelled answers.

    Documents are indexed under their own alias and user, so real data is
    never touched. Questions run through ``SearchService.retrieve``, the same
    pipeline the search endpoint uses.
    """

    def __init__(
        self,
        vectors: QdrantVectorStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        reranker: Reranker,
        spec: ModelSpec,
        pair_tokens: PairTokens | None = None,
    ) -> None:
        self.vectors = vectors
        self.dense = dense
        self.sparse = sparse
        self.spec = spec
        self.pair_tokens = pair_tokens
        self.reranker = _RememberingReranker(reranker)
        # retrieve() never reads the database or the cache; search() would.
        self.search = SearchService(
            cast(AsyncSession, None),
            dense,
            sparse,
            self.reranker,
            vectors,
            RedisCache(None),
        )

    async def run(
        self,
        documents: Sequence[tuple[str, bytes]],
        questions: EvaluationQuestionSet,
        *,
        rebuild: bool = False,
        copy_document: str | None = None,
    ) -> EvaluationReport:
        """Index, check the labels, score every setup, check limits and copies.

        Raises:
            ValueError: A label names an unknown file or matches no chunk.
        """
        ids = await self.index(documents, rebuild=rebuild)
        problems = await self.check_labels(questions, ids)
        missing = [problem for problem in problems if problem.matching_chunks == 0]
        if missing:
            raise ValueError(
                EvaluationMessages.LABELS_NOT_FOUND.format(count=len(missing))
            )

        modes = await self.evaluate(questions, ids)
        depths = await self.rerank_depths(questions, ids)
        cutoff = None
        if self.pair_tokens is not None:
            cutoff = await self.reranker_cutoff(questions, ids, self.pair_tokens)
        copy_check = None
        if copy_document is not None:
            data = dict(documents)[copy_document]
            copy_check = await self.copy_check(copy_document, data, ids)
        everything = self.vectors.owner_filter(EVALUATION_USER_UUID, list(ids.values()))
        return EvaluationReport(
            documents=len(ids),
            chunks=await self.vectors.count(everything),
            questions=len(questions.questions),
            unanswerable=sum(1 for q in questions.questions if not q.relevant),
            k=get_settings().RERANKER_TOP_K,
            modes=modes,
            rerank_depths=depths,
            reranker_cutoff=cutoff,
            copy_check=copy_check,
        )

    async def index(
        self, documents: Sequence[tuple[str, bytes]], *, rebuild: bool = False
    ) -> dict[str, UUID]:
        """Index each document not indexed yet; its ID comes from its bytes.

        ``rebuild`` starts from an empty collection, e.g. after chunking changed.
        """
        await self._prepare_collection(rebuild)
        ids: dict[str, UUID] = {}
        for name, data in documents:
            document_uuid = uuid5(
                EVALUATION_NAMESPACE, hashlib.sha256(data).hexdigest()
            )
            ids[name] = document_uuid
            mine = self.vectors.owner_filter(EVALUATION_USER_UUID, [document_uuid])
            if await self.vectors.count(mine):
                logger.info(f"Evaluation: {name} already indexed")
                continue
            chunks = await self._index_one(name, data, document_uuid)
            logger.info(f"Evaluation: indexed {name}, {chunks} chunks")
        return ids

    async def check_labels(
        self, questions: EvaluationQuestionSet, ids: dict[str, UUID]
    ) -> list[LabelProblem]:
        """Labels that match no chunk, or too many to say which one answers.

        Raises:
            ValueError: A label names a file that is not among the documents.
        """
        named = {label.file for q in questions.questions for label in q.relevant}
        unknown = sorted(named - ids.keys())
        if unknown:
            raise ValueError(
                EvaluationMessages.UNKNOWN_FILES.format(files=", ".join(unknown))
            )

        chunks = await self.vectors.list_chunks(
            self.vectors.owner_filter(EVALUATION_USER_UUID, list(ids.values()))
        )
        texts = [(c.payload.filename, normalize_text(c.payload.text)) for c in chunks]
        problems = []
        for question in questions.questions:
            for label in question.relevant:
                phrase = normalize_text(label.contains)
                count = sum(
                    1 for file, text in texts if file == label.file and phrase in text
                )
                if count == 0 or count > EVALUATION_LABEL_MAX_MATCHES:
                    problems.append(
                        LabelProblem(
                            question_id=question.id,
                            file=label.file,
                            contains=label.contains,
                            matching_chunks=count,
                        )
                    )
                    logger.warning(
                        f"Evaluation label {question.id}: '{label.contains}' "
                        f"matches {count} chunks of {label.file}"
                    )
        return problems

    async def evaluate(
        self, questions: EvaluationQuestionSet, ids: dict[str, UUID]
    ) -> list[ModeScores]:
        """Score keyword search, then semantic and hybrid at each MMR lambda.

        The configured lambda and ``EVALUATION_MMR_LAMBDAS``. Lambda 1 keeps only
        MMR's copy skipping, so the rows show what the variety part adds or costs.
        """
        settings = get_settings()
        ready = list(ids.values())
        lambdas = sorted({settings.MMR_LAMBDA, *EVALUATION_MMR_LAMBDAS})
        candidates = {
            mode: await self._candidate_recall(mode, questions, ready)
            for mode in (SearchType.SEMANTIC, SearchType.HYBRID)
        }
        scores = [await self._score(SearchType.KEYWORD, None, None, questions, ready)]
        for mmr_lambda in lambdas:
            for mode in (SearchType.SEMANTIC, SearchType.HYBRID):
                scores.append(
                    await self._score(
                        mode, mmr_lambda, candidates[mode], questions, ready
                    )
                )
        return scores

    async def rerank_depths(
        self, questions: EvaluationQuestionSet, ids: dict[str, UUID]
    ) -> list[DepthScores]:
        """Hybrid search with the reranker reading more or fewer candidates.

        More candidates can reach an answer Qdrant ranked low, but every pair
        costs reranker time on each question.
        """
        ready = list(ids.values())
        depths = []
        for candidates in EVALUATION_RERANK_DEPTHS:
            with _overridden(RERANKER_CANDIDATES=candidates):
                scores, _, _ = await self._ask(SearchType.HYBRID, questions, ready)
            values = list(scores.values())
            logger.info(f"Evaluation: scored hybrid, {candidates} candidates")
            depths.append(
                DepthScores(
                    candidates=candidates,
                    hit_rate=_mean([float(s.hit) for s in values]),
                    mrr=_mean([s.reciprocal_rank for s in values]),
                    recall=_mean([s.recall for s in values]),
                    missed=[qid for qid, score in scores.items() if not score.hit],
                    rerank_seconds=candidates * self.reranker.seconds_per_pair,
                )
            )
        return depths

    async def reranker_cutoff(
        self,
        questions: EvaluationQuestionSet,
        ids: dict[str, UUID],
        pair_tokens: PairTokens,
    ) -> RerankerCutoff:
        """Find answers the reranker cannot read: past its limit after the question."""
        chunks = await self.vectors.list_chunks(
            self.vectors.owner_filter(EVALUATION_USER_UUID, list(ids.values()))
        )
        texts = [chunk.payload.text for chunk in chunks]
        limit = pair_tokens.limit
        over = await asyncio.to_thread(
            lambda: sum(1 for text in texts if pair_tokens("", text) > limit)
        )
        cut_off: list[str] = []
        latest = 0
        for question in _answerable(questions):
            for label in question.relevant:
                ends = []
                for chunk in chunks:
                    if chunk.payload.filename != label.file:
                        continue
                    text = chunk.payload.text
                    end = answer_end(
                        pair_tokens, question.question, text, label.contains
                    )
                    if end is not None:
                        ends.append(end)
                if not ends:
                    continue
                latest = max(latest, *ends)
                if min(ends) > pair_tokens.limit:
                    cut_off.append(question.id)
        return RerankerCutoff(
            limit=pair_tokens.limit,
            chunks_over_limit=over,
            answers_cut_off=cut_off,
            latest_answer_end=latest,
        )

    async def copy_check(
        self, name: str, data: bytes, ids: dict[str, UUID]
    ) -> CopyCheck:
        """Compare real copies of one document with chunks that differ.

        The copies are the document as Markdown text, as when a PDF is saved in
        another format, and that text with a footer line every few paragraphs.
        Chunk edges land differently in a copy, as they would for a real one.
        """
        threshold = get_settings().MMR_DUPLICATE_SIMILARITY
        extracted = await asyncio.to_thread(extract, name, data)
        document_id = ids.get(name)
        stored = (
            await self.vectors.list_chunks(
                self.vectors.owner_filter(EVALUATION_USER_UUID, [document_id]),
                with_dense=True,
            )
            if document_id
            else []
        )
        # Indexed already: reuse its stored vectors; otherwise chunk and embed it.
        original = [chunk.dense for chunk in stored if chunk.dense]
        if not original:
            original = await self._chunk_vectors(extracted)
        text = extracted.export_to_markdown()
        copies = {"text copy": text, "text copy with footers": _with_footers(text)}

        spreads: dict[str, SimilaritySpread] = {}
        copy_similarities: list[float] = []
        for label, copy_text in copies.items():
            copy = await asyncio.to_thread(extract, "copy.txt", copy_text.encode())
            similarities = nearest_similarity(await self._chunk_vectors(copy), original)
            spreads[label] = _spread(similarities)
            copy_similarities.extend(similarities)

        corpus = await self.vectors.list_chunks(
            self.vectors.owner_filter(EVALUATION_USER_UUID, list(ids.values())),
            with_dense=True,
        )
        different = nearest_similarity([c.dense for c in corpus if c.dense])
        return CopyCheck(
            document=name,
            threshold=threshold,
            copies=spreads,
            different=_spread(different),
            copies_caught=_share_at_least(copy_similarities, threshold),
            different_blocked=_share_at_least(different, threshold),
        )

    async def _prepare_collection(self, rebuild: bool) -> None:
        """Point the alias at an empty or reusable collection for this model."""
        expected = collection_name(self.vectors.alias, self.spec.name)
        current = await self.vectors.alias_target()
        if current is not None and (rebuild or current != expected):
            await self.vectors.delete_collection(current)
        await self.vectors.ensure_collection(self.spec)

    async def _index_one(self, name: str, data: bytes, document_uuid: UUID) -> int:
        """Extract, chunk, embed and upsert one document, as ingestion does."""
        extracted = await asyncio.to_thread(extract, name, data)
        chunks = await asyncio.to_thread(chunk_document, extracted, self.spec.name)
        texts = [chunk.embed_text for chunk in chunks]
        dense = await asyncio.to_thread(self.dense.embed_passages, texts)
        sparse = await asyncio.to_thread(self.sparse.embed_passages, texts)
        await self.vectors.upsert(
            IngestionService.chunk_points(
                document_uuid,
                EVALUATION_USER_UUID,
                name,
                self.spec.name,
                chunks,
                dense,
                sparse,
            )
        )
        return len(chunks)

    async def _chunk_vectors(self, document: DoclingDocument) -> list[list[float]]:
        """The document's chunks as dense vectors, without storing them."""
        chunks = await asyncio.to_thread(chunk_document, document, self.spec.name)
        texts = [chunk.embed_text for chunk in chunks]
        return await asyncio.to_thread(self.dense.embed_passages, texts)

    async def _candidate_recall(
        self, mode: SearchType, questions: EvaluationQuestionSet, ready: list[UUID]
    ) -> float:
        """Recall of what Qdrant fetches, as ``retrieve`` does before MMR."""
        fetch = get_settings().SEARCH_FETCH_CANDIDATES
        query_filter = self.vectors.owner_filter(EVALUATION_USER_UUID, ready)
        recalls = []
        for question in _answerable(questions):
            normalized = normalize_query(question.question)
            dense = await asyncio.to_thread(self.dense.embed_query, normalized)
            if mode is SearchType.SEMANTIC:
                hits = await self.vectors.search_dense(dense, query_filter, fetch)
            else:
                sparse = await asyncio.to_thread(self.sparse.embed_query, normalized)
                hits = await self.vectors.search_hybrid(
                    dense, sparse, query_filter, prefetch_limit=fetch, limit=fetch
                )
            score = score_results(_results(hits), _labels(question), max(len(hits), 1))
            recalls.append(score.recall)
        return _mean(recalls)

    async def _score(
        self,
        mode: SearchType,
        mmr_lambda: float | None,
        candidate_recall: float | None,
        questions: EvaluationQuestionSet,
        ready: list[UUID],
    ) -> ModeScores:
        """Ask every question with one setup and average the scores."""
        with _overridden(MMR_LAMBDA=mmr_lambda):
            scores, top_answerable, top_unanswerable = await self._ask(
                mode, questions, ready
            )

        values = list(scores.values())
        label = (
            mode.value if mmr_lambda is None else f"{mode.value} lambda {mmr_lambda}"
        )
        logger.info(f"Evaluation: scored {label}")
        return ModeScores(
            mode=mode,
            mmr_lambda=mmr_lambda,
            questions=len(values),
            hit_rate=_mean([float(s.hit) for s in values]),
            mrr=_mean([s.reciprocal_rank for s in values]),
            precision=_mean([s.precision for s in values]),
            recall=_mean([s.recall for s in values]),
            candidate_recall=candidate_recall,
            top_score_answerable=_mean(top_answerable),
            top_score_unanswerable=(
                _mean(top_unanswerable) if top_unanswerable else None
            ),
            missed=[qid for qid, score in scores.items() if not score.hit],
        )

    async def _ask(
        self, mode: SearchType, questions: EvaluationQuestionSet, ready: list[UUID]
    ) -> tuple[dict[str, RetrievalScore], list[float], list[float]]:
        """Each answerable question's score, then the top scores with and without."""
        k = get_settings().RERANKER_TOP_K
        scores: dict[str, RetrievalScore] = {}
        top_answerable: list[float] = []
        top_unanswerable: list[float] = []
        for question in questions.questions:
            hits = await self.search.retrieve(
                EVALUATION_USER_UUID,
                question.question,
                normalize_query(question.question),
                mode,
                ready,
            )
            top = hits[0].score if hits else 0.0
            if not question.relevant:
                top_unanswerable.append(top)
                continue
            top_answerable.append(top)
            scores[question.id] = score_results(_results(hits), _labels(question), k)
        return scores, top_answerable, top_unanswerable


class _RememberingReranker:
    """Scores each (question, text) pair once.

    The lambda setups rerank mostly the same candidates; on CPU each pair costs
    about a quarter of a second, so this halves the run.
    """

    def __init__(self, reranker: Reranker) -> None:
        self.reranker = reranker
        self.scores: dict[tuple[str, str], float] = {}
        self.seconds = 0.0
        self.pairs = 0

    @property
    def seconds_per_pair(self) -> float:
        """Measured on the pairs the real reranker scored."""
        return self.seconds / self.pairs if self.pairs else 0.0

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        new = [
            text for text in dict.fromkeys(texts) if (query, text) not in self.scores
        ]
        started = time.perf_counter()
        fresh = self.reranker.rerank(query, new)
        if new:
            self.seconds += time.perf_counter() - started
            self.pairs += len(new)
        for text, score in zip(new, fresh, strict=True):
            self.scores[query, text] = score
        return [self.scores[query, text] for text in texts]


@contextmanager
def _overridden(**values: Any) -> Generator[None, None, None]:
    """Search with these settings for a while; a None value is left alone."""
    settings = get_settings()
    before = {name: getattr(settings, name) for name in values}
    for name, value in values.items():
        if value is not None:
            setattr(settings, name, value)
    try:
        yield
    finally:
        for name, value in before.items():
            setattr(settings, name, value)


def _answerable(questions: EvaluationQuestionSet) -> list[EvaluationQuestion]:
    return [question for question in questions.questions if question.relevant]


def _labels(question: EvaluationQuestion) -> list[Label]:
    return [(label.file, label.contains) for label in question.relevant]


def _results(hits: Sequence[SearchHit]) -> list[Result]:
    return [(hit.payload.filename, hit.payload.text) for hit in hits]


def _with_footers(text: str) -> str:
    """The text with a footer line after every few paragraphs, as printed copies get."""
    paragraphs = text.split("\n\n")
    out = []
    for number, paragraph in enumerate(paragraphs, 1):
        out.append(paragraph)
        if number % _FOOTER_EVERY == 0:
            out.append(f"Printed copy - page {number // _FOOTER_EVERY}")
    return "\n\n".join(out)


def _spread(values: Sequence[float]) -> SimilaritySpread:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return SimilaritySpread(count=0, lowest=0, p5=0, median=0, p95=0, highest=0)
    p5, median, p95 = np.percentile(array, [5, 50, 95])
    return SimilaritySpread(
        count=int(array.size),
        lowest=float(array.min()),
        p5=float(p5),
        median=float(median),
        p95=float(p95),
        highest=float(array.max()),
    )


def _share_at_least(values: Sequence[float], threshold: float) -> float:
    return sum(1 for v in values if v >= threshold) / len(values) if values else 0.0


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
