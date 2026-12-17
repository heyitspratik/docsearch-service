"""Follow-up rewriting and rephrasing, with a fake LLM."""

from collections.abc import AsyncGenerator, Sequence

import pytest

from app.exceptions import ExternalServiceError
from app.helpers.llm_helper import ChatMessage, LLMUsage, ProviderConfig
from app.helpers.prompt_helper import FOLLOW_UP_PROMPT, REPHRASE_PROMPT
from app.helpers.rewrite_helper import (
    HISTORY_ANSWER_CHARS,
    clean_reply,
    rephrase_for_documents,
    rewrite_follow_up,
)
from tests.fakes import FakeLLMProvider

CONFIG = ProviderConfig(
    model_id="fake", api_key=None, base_url=None, timeout=1, max_output_tokens=50
)
HISTORY = [
    ChatMessage(role="user", content="How long is the notice period?"),
    ChatMessage(role="assistant", content="30 days [1]."),
]


def llm(reply: str) -> FakeLLMProvider:
    return FakeLLMProvider(CONFIG, answer=reply)


class FailingLLM:
    """An ``LLMProvider`` whose API call fails, as when the provider is down."""

    async def stream(
        self, system: str, messages: Sequence[ChatMessage]
    ) -> AsyncGenerator[str | LLMUsage, None]:
        raise ExternalServiceError("down")
        yield ""  # pragma: no cover - makes this an async generator


async def test_first_question_is_used_as_is_without_calling_the_llm() -> None:
    fake = llm("should not be used")

    assert await rewrite_follow_up(fake, [], "How long is it?") == "How long is it?"
    assert fake.calls == []


async def test_follow_up_becomes_standalone_using_the_chat() -> None:
    fake = llm("How long is the notice period for managers?")

    result = await rewrite_follow_up(fake, HISTORY, "And for managers?")

    assert result == "How long is the notice period for managers?"
    [(system, [message])] = fake.calls
    assert system == FOLLOW_UP_PROMPT
    assert "User: How long is the notice period?" in message.content
    assert "Assistant: 30 days [1]." in message.content
    assert message.content.endswith("Last question: And for managers?")


async def test_long_earlier_answers_are_cut_but_questions_are_kept() -> None:
    long_question = "q" * (HISTORY_ANSWER_CHARS + 50)
    history = [
        ChatMessage(role="user", content=long_question),
        ChatMessage(role="assistant", content="a" * (HISTORY_ANSWER_CHARS + 50)),
    ]
    fake = llm("Standalone?")

    await rewrite_follow_up(fake, history, "Why?")

    prompt = fake.calls[0][1][0].content
    assert long_question in prompt
    assert "a" * HISTORY_ANSWER_CHARS + "…" in prompt
    assert "a" * (HISTORY_ANSWER_CHARS + 1) not in prompt


async def test_rephrase_uses_its_own_prompt() -> None:
    fake = llm("What notice is given to employees who are laid off?")

    result = await rephrase_for_documents(fake, "If my position is cut, how long?")

    assert result == "What notice is given to employees who are laid off?"
    assert fake.calls[0][0] == REPHRASE_PROMPT


@pytest.mark.parametrize(
    "call",
    [
        lambda m: rewrite_follow_up(m, HISTORY, "And for managers?"),
        lambda m: rephrase_for_documents(m, "And for managers?"),
    ],
)
async def test_a_failing_llm_leaves_the_question_unchanged(call: object) -> None:
    assert await call(FailingLLM()) == "And for managers?"  # type: ignore[operator]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Standalone question: How long?", "How long?"),
        ('"How long?"', "How long?"),
        ("\n\n  How long?\nBecause the user asked…", "How long?"),
        ("", "fallback"),
        ("   \n  ", "fallback"),
        ("x" * 1001, "fallback"),
    ],
)
def test_clean_reply_keeps_only_the_question(reply: str, expected: str) -> None:
    assert clean_reply(reply, "fallback") == expected
