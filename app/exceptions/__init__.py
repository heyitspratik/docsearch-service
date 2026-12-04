"""Application errors and their HTTP rendering."""

from app.exceptions.base_exception import BaseError
from app.exceptions.common_exceptions import (
    BadRequestError,
    ConflictError,
    ExternalServiceError,
    ForbiddenError,
    NotFoundError,
    ServiceUnavailableError,
    TooManyRequestsError,
    UnauthorizedError,
    UnprocessableEntityError,
)
from app.exceptions.document_exceptions import ExtractionError, FileValidationError
from app.exceptions.handlers import register_exception_handlers
from app.exceptions.llm_exceptions import LLMRefusalError

__all__ = [
    "BadRequestError",
    "BaseError",
    "ConflictError",
    "ExternalServiceError",
    "ExtractionError",
    "FileValidationError",
    "ForbiddenError",
    "LLMRefusalError",
    "NotFoundError",
    "ServiceUnavailableError",
    "TooManyRequestsError",
    "UnauthorizedError",
    "UnprocessableEntityError",
    "register_exception_handlers",
]
