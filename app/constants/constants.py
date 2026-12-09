"""Fixed values. Plain data only: nothing here may import a library module."""

from typing import Final
from uuid import UUID

# --- Settings ---
ASYNC_DRIVERS = ("+asyncpg", "+aiomysql", "+asyncmy", "+aiosqlite", "+psycopg")

# --- Database ---
# Explicit names so Alembic can generate reversible constraint drops.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# --- Logging ---
# LogRecord's own attributes; anything else on a record is an ``extra`` field.
LOG_RECORD_RESERVED_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
        "request_id",
    }
)

# --- Request context ---
REQUEST_ID_HEADER = "x-request-id"
PROCESS_TIME_HEADER = "x-process-time"
#: Key under which the correlation id is stored on the ASGI scope.
SCOPE_REQUEST_ID_KEY = "app_request_id"

# --- Auth ---
# Keycloak signs access tokens with RS256 by default. Pinning the algorithm
# stops a token from choosing a weaker one, such as "none" or HS256.
JWT_ALGORITHMS = ["RS256"]
JWT_REQUIRED_CLAIMS = ["exp", "iat", "iss", "aud", "sub"]
JWKS_TIMEOUT_SECONDS = 5.0

# --- Documents ---
#: Same length as ``document_master.filename``.
MAX_FILENAME_LENGTH = 255
# Docling reads plain text through its Markdown reader.
DOCLING_EXTENSIONS = {".txt": ".md"}

# --- Ingestion ---
#: First retry delay; each retry doubles it (10 s, 20 s, 40 s, 80 s, 160 s).
INGEST_RETRY_BASE_SECONDS = 10
#: One run per document at a time. Longer than the slowest ingest, shorter than
#: Redis's 1 h visibility timeout, so a crashed run's lock is gone on restore.
INGEST_LOCK_SECONDS = 50 * 60
#: A message that finds the lock taken runs again this long after it expires.
INGEST_RECHECK_MARGIN_SECONDS = 5
#: How often beat looks for documents stuck in ``queued``.
REQUEUE_CHECK_SECONDS = 5 * 60

# --- Vector store (Qdrant) ---
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
# Qdrant's defaults: links per graph node, and how widely each insert searches.
HNSW_M = 16
HNSW_EF_CONSTRUCT = 100
#: Payload fields every search filters on, indexed so the filter stays fast.
PAYLOAD_INDEX_FIELDS = ("user_uuid", "document_id")
#: Points per upsert request; keeps each request a few MB.
UPSERT_BATCH_SIZE = 256
#: Re-index catch-up also takes documents ready this long before it started,
#: in case the worker's clock is a little behind.
REINDEX_CATCH_UP_MARGIN_SECONDS = 60

# --- Search ---
#: Longest search question accepted; longer text is not a question.
SEARCH_QUERY_MAX_LENGTH = 1000
#: Prefix of every search cache key; bump the version when a cached format changes.
CACHE_KEY_PREFIX = "search:v1"

# --- Retrieval evaluation ---
#: The evaluation indexes its documents under this alias, apart from real data.
EVALUATION_COLLECTION_ALIAS = "evaluation_chunks"
#: Owner of the evaluation's chunks; no real user has this ID.
EVALUATION_USER_UUID = "evaluation"
#: Seeds each evaluation document's ID from its hash, so reruns find it indexed.
EVALUATION_NAMESPACE = UUID("6f1c2b9e-3d4a-4e8f-9b7c-1a2d3e4f5a6b")
#: A label matching more chunks than this is too vague to say which one answers.
EVALUATION_LABEL_MAX_MATCHES = 3
#: MMR lambdas compared besides the configured one: variety on and off.
EVALUATION_MMR_LAMBDAS = (0.7, 1.0)
#: How many candidates the reranker reads, compared on hybrid search.
EVALUATION_RERANK_DEPTHS = (20, 40, 60)

# --- LLM ---
#: Claude's effort for chat answers; low keeps the first words quick.
ANTHROPIC_EFFORT: Final = "low"
#: Beta that lets a declined Claude request be retried on another model.
ANTHROPIC_FALLBACK_BETA: Final = "server-side-fallback-2026-07-01"
#: The OpenAI SDK needs some key; keyless servers such as Ollama ignore it.
PLACEHOLDER_API_KEY = "no-key"
#: Turns Qwen3's thinking off through Ollama's OpenAI-compatible API.
OLLAMA_REASONING_EFFORT: Final = "none"

# --- Chats ---
#: Longest chat title a user can set.
CHAT_TITLE_MAX_LENGTH = 200
#: Chats shown per sidebar page, and the most one page may ask for.
CHAT_PAGE_SIZE = 30
#: Messages shown per chat page, and the most one page may ask for.
MESSAGE_PAGE_SIZE = 50
#: Upper bound for either page size.
PAGE_SIZE_MAX = 100
