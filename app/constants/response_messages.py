"""User-facing response messages.

Internal log messages stay next to the code that logs them.
"""


class ErrorMessages:
    """Default messages for the common exceptions."""

    BAD_REQUEST = "The request could not be processed"
    UNAUTHORIZED = "Authentication is required"
    FORBIDDEN = "You do not have permission to perform this action"
    NOT_FOUND = "The requested resource was not found"
    CONFLICT = "The request conflicts with the current state of the resource"
    UNPROCESSABLE_ENTITY = "The request could not be processed"
    TOO_MANY_REQUESTS = "Too many requests"
    EXTERNAL_SERVICE_ERROR = "An upstream service failed"
    SERVICE_UNAVAILABLE = "The service is temporarily unavailable"
    INTERNAL_SERVER_ERROR = "An unexpected error occurred"
    VALIDATION_ERROR = "Request validation failed"
    INVALID_VALUE = "Invalid value"


class HealthMessages:
    """Messages returned by the health endpoints."""

    SERVICE_HEALTHY = "Service is healthy"
    SERVICE_DEGRADED = "Service is degraded"
    VERSION_FETCHED = "Version fetched successfully"

    DATABASE_CONNECTION_SUCCESSFUL = "Database connection successful"
    DATABASE_CONNECTION_FAILED = "Database connection failed"
    REDIS_CONNECTION_SUCCESSFUL = "Redis connection successful"
    REDIS_CONNECTION_FAILED = "Redis connection failed"
    QDRANT_CONNECTION_SUCCESSFUL = "Qdrant connection successful"
    QDRANT_CONNECTION_FAILED = "Qdrant connection failed"
    MONGO_CONNECTION_SUCCESSFUL = "MongoDB connection successful"
    MONGO_CONNECTION_FAILED = "MongoDB connection failed"
    S3_CONNECTION_SUCCESSFUL = "S3 bucket reachable"
    S3_CONNECTION_FAILED = "S3 bucket unreachable"
    DEPENDENCIES_UNREACHABLE = "One or more dependencies are unreachable"


class AuthMessages:
    """Messages returned when a request's token is rejected."""

    # S105 reads "TOKEN" in the name as a password; these are messages.
    MISSING_TOKEN = "Missing bearer token"  # noqa: S105
    INVALID_TOKEN = "Invalid access token"  # noqa: S105
    TOKEN_EXPIRED = "Access token has expired"  # noqa: S105
    KEYS_UNAVAILABLE = "Cannot verify access tokens right now"


class UserMessages:
    """Messages returned by the user endpoints."""

    CURRENT_USER_FETCHED = "Current user fetched successfully"


class DatabaseMessages:
    """Messages raised by the database client and services."""

    ID_OR_UUID_REQUIRED = "At least one of id or uuid is required"
    ENGINE_NOT_INITIALIZED = "Database engine not initialized"
    SESSION_FACTORY_NOT_INITIALIZED = "Session factory not initialized"


class RedisMessages:
    """Messages raised by the redis client."""

    CLIENT_NOT_INITIALIZED = "Redis client not initialized"
    EXTRA_REQUIRED = (
        "REDIS_ENABLED=true requires the 'redis' extra: uv sync --extra redis"
    )


class QdrantMessages:
    """Messages raised by the qdrant client."""

    CLIENT_NOT_INITIALIZED = "Qdrant client not initialized"
    ALIAS_MODEL_MISMATCH = (
        "Alias {alias} points to {current}, but {model} needs {expected}. "
        "Re-index, or set EMBEDDING_DENSE_MODEL back"
    )


class MongoMessages:
    """Messages raised by the mongo client."""

    CLIENT_NOT_INITIALIZED = "MongoDB client not initialized"


class LangfuseMessages:
    """Messages raised by the Langfuse client."""

    CLIENT_NOT_INITIALIZED = "Langfuse client not initialized"


class S3Messages:
    """Messages raised by the s3 client."""

    CLIENT_NOT_INITIALIZED = "S3 client not initialized"
    OBJECT_NOT_FOUND = "File not found in storage"


class UploadMessages:
    """Why an uploaded file was rejected. Shown per file in the upload response."""

    UNSUPPORTED_TYPE = "Unsupported file type. Allowed: {allowed}"
    EMPTY_FILE = "File is empty"
    TOO_LARGE = "File is larger than {max_mb} MB"
    INVALID_CONTENT = "File is not a valid {extension} file"
    TOO_MANY_FILES = "At most {max_files} files can be uploaded at once"
    DUPLICATE = "Already uploaded as {filename}"
    ALL_FILES_REJECTED = "None of the files could be accepted"


class ExtractionMessages:
    """Why a stored file could not be read. Saved in ``document_master.error``."""

    UNREADABLE = "The file could not be read"
    NO_TEXT = "No text was found in the file"


class IngestionMessages:
    """Why ingestion stopped, other than an unreadable file. Saved in ``error``."""

    FILE_MISSING = "The uploaded file is missing from storage"
    RETRIES_EXHAUSTED = "Processing failed after {attempts} attempts. Upload it again"


class ReindexMessages:
    """Why a re-index stopped before switching the alias."""

    ALREADY_ON_MODEL = "Alias {alias} already points to {collection}; nothing to do"
    EXTRACTION_MISSING = (
        "No saved extraction for {count} ready documents ({documents}); "
        "the alias was not switched"
    )


class EvaluationMessages:
    """Problems with the evaluation's questions or documents."""

    DUPLICATE_IDS = "Question IDs must be unique; repeated: {ids}"
    NO_LABELS = "A question without labels cannot be scored"
    UNKNOWN_FILES = "Labels name files that are not in the documents: {files}"
    LABELS_NOT_FOUND = "{count} labels match no chunk; fix them before scoring"
    NO_DOCUMENTS = "No PDF, DOCX or TXT files in {folder}"


class EmbeddingMessages:
    """Problems with the configured embedding model."""

    UNKNOWN_MODEL = "Unknown embedding model {name}. Known models: {known}"


class LLMMessages:
    """Problems with an LLM provider."""

    NO_ADAPTER = "No adapter for LLM provider {provider}. Known: {known}"
    NO_API_KEY = "LLM provider {provider} has no API key set"
    PROVIDER_FAILED = (
        "The {provider} model could not answer. Try again or pick another model"
    )
    REFUSED = "The model declined to answer this question"


class LLMModelMessages:
    """Messages returned by the models endpoint."""

    LIST_FETCHED = "Models fetched"
    NOT_AVAILABLE = "This model is not available; pick one from /models"


class DocumentMessages:
    """Messages returned by the document endpoints."""

    UPLOAD_ACCEPTED = "Upload received; accepted files are queued for processing"
    LIST_FETCHED = "Documents fetched"
    METADATA_FETCHED = "Document details fetched"
    STATUS_FETCHED = "Document status fetched"
    DELETE_ACCEPTED = "Document deleted; its files and search data are being removed"
    NOT_FOUND = "Document not found"


class ChatMessages:
    """Messages returned by the chat endpoints."""

    CREATED = "Chat created"
    LIST_FETCHED = "Chats fetched"
    FETCHED = "Chat fetched"
    RENAMED = "Chat renamed"
    DELETED = "Chat deleted"
    NOT_FOUND = "Chat not found"
    DOCUMENTS_NOT_FOUND = "Some tagged documents are not yours or were deleted"


class SearchMessages:
    """Messages returned by the search endpoint."""

    RESULTS_FETCHED = "Search results fetched"
