"""Turn a chat question into better search text with the chat's LLM."""

import re
from collections.abc import Sequence
from contextlib import aclosing

from app.constants import SEARCH_QUERY_MAX_LENGTH
from app.exceptions import ExternalServiceError, LLMRefusalError
from app.helpers.llm_helper import ChatMessage, LLMProvider
from app.helpers.prompt_helper import FOLLOW_UP_PROMPT, REPHRASE_PROMPT
from app.log import get_logger

logger = get_logger(__name__)

#: Earlier answers are cut to this many characters; the topic is near the start.
HISTORY_ANSWER_CHARS = 500

# A label some models put in front of their reply, e.g. "Standalone question:".
_LABEL = re.compile(r"^(standalone |rephrased |rewritten )?question:\s*", re.I)


async def rewrite_follow_up(
    llm: LLMProvider, history: Sequence[ChatMessage], question: str
) -> str:
    """The question made standalone using the chat so far; unchanged without history.

    Falls back to the question as asked if the LLM fails or replies with nothing.
    """
    if not history:
        return question
    lines = [f"{message.role.capitalize()}: {_shorten(message)}" for message in history]
    prompt = "Chat so far:\n" + "\n".join(lines) + f"\n\nLast question: {question}"
    return await _ask(llm, FOLLOW_UP_PROMPT, prompt, fallback=question)


async def rephrase_for_documents(llm: LLMProvider, question: str) -> str:
    """The question in the documents' usual words; unchanged if the LLM fails."""
    return await _ask(llm, REPHRASE_PROMPT, question, fallback=question)


async def _ask(llm: LLMProvider, system: str, prompt: str, fallback: str) -> str:
    """One short reply as plain text; ``fallback`` when there is none to use."""
    pieces: list[str] = []
    try:
        async with aclosing(
            llm.stream(system, [ChatMessage(role="user", content=prompt)])
        ) as stream:
            async for item in stream:
                if isinstance(item, str):
                    pieces.append(item)
    except (ExternalServiceError, LLMRefusalError) as error:
        # Search still works with the question as asked; only the rewrite is lost.
        logger.warning(f"Query rewrite skipped: {error}")
        return fallback
    return clean_reply("".join(pieces), fallback)


def clean_reply(text: str, fallback: str) -> str:
    """The first line without quotes or a label; ``fallback`` if empty or too long."""
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = _LABEL.sub("", line).strip().strip("\"'").strip()
    if not line or len(line) > SEARCH_QUERY_MAX_LENGTH:
        return fallback
    return line


def _shorten(message: ChatMessage) -> str:
    """An answer cut to its start; questions are kept whole."""
    if message.role == "assistant" and len(message.content) > HISTORY_ANSWER_CHARS:
        return message.content[:HISTORY_ANSWER_CHARS] + "…"
    return message.content
