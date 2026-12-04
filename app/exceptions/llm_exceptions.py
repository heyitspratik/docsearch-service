"""Errors raised while asking an LLM for an answer."""

from app.constants import LLMMessages
from app.exceptions.common_exceptions import UnprocessableEntityError


class LLMRefusalError(UnprocessableEntityError):
    """The model declined to answer, so retrying the same question will not help."""

    message = LLMMessages.REFUSED
