"""Application enums."""

from enum import IntEnum, StrEnum


class Environment(StrEnum):
    """Deployment environment."""

    LOCAL = "local"
    TEST = "test"
    DEV = "dev"
    STAGING = "staging"
    PRODUCTION = "production"

    @property
    def is_production(self) -> bool:
        """Whether this environment holds real user data."""
        return self is Environment.PRODUCTION


class LogLevel(StrEnum):
    """Standard library log levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class HealthStatus(StrEnum):
    """Status reported by the health endpoints."""

    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"


class DocumentStatus(IntEnum):
    """Where a document is: each ingest stage, then ready, failed or deleted.

    Stored as its number. A deleted document keeps its row; its chunks,
    vectors and files are removed.
    """

    QUEUED = 1
    EXTRACTING = 2
    CHUNKING = 3
    EMBEDDING = 4
    INDEXING = 5
    READY = 6
    FAILED = 7
    DELETED = 8


class TaskQueue(StrEnum):
    """Celery queues: heavy ingestion is kept apart from quick jobs."""

    INGEST = "ingest"
    DEFAULT = "default"


class ChunkType(StrEnum):
    """What a chunk holds: ``TABLE`` when it contains a table or rows of one."""

    TEXT = "text"
    TABLE = "table"


class SearchType(StrEnum):
    """How chunks are found: by words, by meaning, or both fused."""

    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class ScoreKind(StrEnum):
    """What a search score means, so it is never compared across kinds."""

    #: BM25 with IDF: unbounded, only comparable within one query.
    BM25 = "bm25"
    #: Cross-encoder relevance after a sigmoid: 0 to 1.
    RERANK = "rerank"


class LLMProviderName(StrEnum):
    """Who serves an ``llm_model`` row; decides its API key and default URL."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


class MessageRole(StrEnum):
    """Who wrote a chat message."""

    USER = "user"
    ASSISTANT = "assistant"


class MessageStatus(StrEnum):
    """How a message ended: in full, stopped by the user, or by an error."""

    COMPLETE = "complete"
    STOPPED = "stopped"
    FAILED = "failed"


class TitleStatus(StrEnum):
    """Whether a chat's title is still being written by the title task."""

    PENDING = "pending"
    READY = "ready"
    FAILED = "failed"


class ErrorCode(StrEnum):
    """Stable codes clients branch on, returned in every error response."""

    BAD_REQUEST = "bad_request"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    CONFLICT = "conflict"
    UNPROCESSABLE_ENTITY = "unprocessable_entity"
    VALIDATION_ERROR = "validation_error"
    TOO_MANY_REQUESTS = "too_many_requests"
    INTERNAL_ERROR = "internal_error"
    EXTERNAL_SERVICE_ERROR = "external_service_error"
    SERVICE_UNAVAILABLE = "service_unavailable"
    HTTP_ERROR = "http_error"
