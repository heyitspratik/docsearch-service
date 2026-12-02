r"""Score search on labelled questions: hit@k, MRR, precision, recall, limits.

Run it in the worker container, which has the models and mounts ``eval/``:

    docker compose exec -e APP_LOG_FORMAT=console worker \
        python -m scripts.evaluate_retrieval

The first run indexes the documents (several minutes); later runs reuse them.
Real data is untouched: the documents go under their own Qdrant alias.
"""

import argparse
import asyncio
from pathlib import Path

import yaml

from app.clients.qdrant.client import qdrant_client
from app.clients.qdrant.service import QdrantVectorStore
from app.constants import EVALUATION_COLLECTION_ALIAS, EvaluationMessages
from app.helpers import ALLOWED_TYPES, get_model_spec
from app.helpers.embedding_helper import get_dense_embedder, get_sparse_embedder
from app.helpers.rerank_helper import HuggingFacePairTokens, get_reranker
from app.log import configure_logging, get_logger
from app.schemas.request import EvaluationQuestionSet
from app.schemas.response import (
    DepthScores,
    EvaluationReport,
    ModeScores,
    SimilaritySpread,
)
from app.services.evaluation_service import EvaluationService
from app.settings import get_settings
from app.workers.worker_clients import worker_clients

logger = get_logger(__name__)

DOCUMENTS = Path("eval/documents")
QUESTIONS = Path("eval/questions.yaml")
#: The copy check uses the smallest document, to keep its extraction short.
COPY_DOCUMENT = "information-security-policy-2026.pdf"


def parse_args() -> argparse.Namespace:
    """Paths, ``--rebuild``, ``--labels-only`` and ``--copy-document``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--documents", type=Path, default=DOCUMENTS)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Index every document again, e.g. after chunking changed",
    )
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="Only index and check that every label matches a chunk",
    )
    parser.add_argument(
        "--copy-document",
        default=COPY_DOCUMENT,
        help="Document the copy cut-off check copies; '' skips the check",
    )
    return parser.parse_args()


def read_documents(folder: Path) -> list[tuple[str, bytes]]:
    """Every PDF, DOCX and TXT in the folder, by name.

    Raises:
        ValueError: The folder has none.
    """
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_TYPES
    )
    if not files:
        raise ValueError(EvaluationMessages.NO_DOCUMENTS.format(folder=folder))
    return [(path.name, path.read_bytes()) for path in files]


async def evaluate(args: argparse.Namespace) -> EvaluationReport | None:
    """Open Qdrant, run the evaluation, close it. None when only checking labels."""
    settings = get_settings()
    documents = read_documents(args.documents)
    questions = EvaluationQuestionSet.model_validate(
        yaml.safe_load(args.questions.read_text(encoding="utf-8"))
    )
    async with worker_clients():
        service = EvaluationService(
            QdrantVectorStore(qdrant_client.client, EVALUATION_COLLECTION_ALIAS),
            get_dense_embedder(),
            get_sparse_embedder(),
            get_reranker(),
            get_model_spec(settings.EMBEDDING_DENSE_MODEL),
            HuggingFacePairTokens(settings.RERANKER_MODEL),
        )
        if args.labels_only:
            ids = await service.index(documents, rebuild=args.rebuild)
            problems = await service.check_labels(questions, ids)
            logger.info(f"Labels checked: {len(problems)} problems")
            return None
        return await service.run(
            documents,
            questions,
            rebuild=args.rebuild,
            copy_document=args.copy_document or None,
        )


def log_report(report: EvaluationReport) -> None:
    """One line per search setup, rerank depth, the reranker limit, copies."""
    logger.info(
        f"{report.documents} documents, {report.chunks} chunks, "
        f"{report.questions} questions ({report.unanswerable} without an answer), "
        f"top {report.k}"
    )
    for scores in report.modes:
        logger.info(_mode_line(scores, report.k))
    logger.info("Rerank depth (hybrid):")
    for depth in report.rerank_depths:
        logger.info(f"  {_depth_line(depth, report.k)}")
    cutoff = report.reranker_cutoff
    if cutoff is not None:
        logger.info(
            f"Reranker limit {cutoff.limit} tokens: {cutoff.chunks_over_limit} chunks "
            f"longer; latest answer ends at {cutoff.latest_answer_end}; "
            f"answers cut off: {', '.join(cutoff.answers_cut_off) or 'none'}"
        )
    check = report.copy_check
    if check is None:
        return
    logger.info(f"Copy check on {check.document}, cut-off {check.threshold}:")
    for name, spread in check.copies.items():
        logger.info(f"  {name}: {_spread_line(spread)}")
    logger.info(f"  closest different chunk: {_spread_line(check.different)}")
    logger.info(
        f"  copies caught {check.copies_caught:.0%}, "
        f"different chunks treated as copies {check.different_blocked:.0%}"
    )


def _mode_line(scores: ModeScores, k: int) -> str:
    name = scores.mode.value
    if scores.mmr_lambda is not None:
        name += f" (MMR lambda {scores.mmr_lambda})"
    line = (
        f"{name}: hit@{k} {scores.hit_rate:.2f}, MRR {scores.mrr:.2f}, "
        f"precision {scores.precision:.2f}, recall {scores.recall:.2f}"
    )
    if scores.candidate_recall is not None:
        line += f", candidate recall {scores.candidate_recall:.2f}"
    line += f"; top score {scores.top_score_answerable:.2f}"
    if scores.top_score_unanswerable is not None:
        line += f" (no answer: {scores.top_score_unanswerable:.2f})"
    if scores.missed:
        line += f"; missed {', '.join(scores.missed)}"
    return line


def _depth_line(depth: DepthScores, k: int) -> str:
    line = (
        f"{depth.candidates} candidates: hit@{k} {depth.hit_rate:.2f}, "
        f"MRR {depth.mrr:.2f}, recall {depth.recall:.2f}, "
        f"rerank {depth.rerank_seconds:.1f} s per question"
    )
    if depth.missed:
        line += f"; missed {', '.join(depth.missed)}"
    return line


def _spread_line(spread: SimilaritySpread) -> str:
    return (
        f"{spread.count} chunks, lowest {spread.lowest:.3f}, 5% {spread.p5:.3f}, "
        f"median {spread.median:.3f}, 95% {spread.p95:.3f}, "
        f"highest {spread.highest:.3f}"
    )


def main() -> None:
    """Run the evaluation and log the scores."""
    args = parse_args()
    configure_logging(get_settings())
    report = asyncio.run(evaluate(args))
    if report is not None:
        log_report(report)


if __name__ == "__main__":
    main()
