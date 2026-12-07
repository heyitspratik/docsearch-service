"""Langfuse tracing around any LLM adapter, with Langfuse faked."""

from collections.abc import AsyncGenerator, Iterator, Sequence
from typing import Any

import pytest

from app.clients.langfuse.client import langfuse_client
from app.constants import LLMProviderName
from app.exceptions import ExternalServiceError
from app.helpers import llm_helper
from app.helpers.llm_helper import (
    ChatMessage,
    LLMUsage,
    ProviderConfig,
    TracedLLMProvider,
    get_llm_provider,
)
from app.settings import Settings
from tests.fakes import FakeLLMProvider

CONFIG = ProviderConfig(
    model_id="qwen3:8b", api_key=None, base_url=None, timeout=5, max_output_tokens=50
)
MESSAGES = [ChatMessage(role="user", content="How much leave?")]


class FakeGeneration:
    """Records what the wrapper tells Langfuse about one call."""

    def __init__(self, **start: Any) -> None:
        self.start = start
        self.updates: dict[str, Any] = {}
        self.ended = False

    def update(self, **values: Any) -> None:
        self.updates.update(values)

    def end(self) -> None:
        self.ended = True


class FakeLangfuse:
    def __init__(self) -> None:
        self.generations: list[FakeGeneration] = []

    def start_observation(self, **start: Any) -> FakeGeneration:
        generation = FakeGeneration(**start)
        self.generations.append(generation)
        return generation


class FailingProvider:
    """Streams one piece, then fails like a dropped connection."""

    async def stream(
        self, system: str, messages: Sequence[ChatMessage]
    ) -> AsyncGenerator[str | LLMUsage, None]:
        yield "Leave"
        raise ExternalServiceError("The ollama model could not answer")


def traced(inner: Any) -> tuple[TracedLLMProvider, FakeLangfuse]:
    langfuse = FakeLangfuse()
    wrapper = TracedLLMProvider(
        inner,
        langfuse,  # type: ignore[arg-type]
        LLMProviderName.OLLAMA,
        "qwen3:8b",
    )
    return wrapper, langfuse


async def test_the_stream_passes_through_unchanged() -> None:
    wrapper, _ = traced(FakeLLMProvider(CONFIG, answer="Leave is 20 days"))

    items = [item async for item in wrapper.stream("system", MESSAGES)]

    assert items == [
        "Leave",
        " is",
        " 20",
        " days",
        LLMUsage(input_tokens=1, output_tokens=4),
    ]


async def test_langfuse_gets_prompt_answer_and_tokens() -> None:
    wrapper, langfuse = traced(FakeLLMProvider(CONFIG, answer="Leave is 20 days"))

    [_ async for _ in wrapper.stream("Use the documents.", MESSAGES)]

    [generation] = langfuse.generations
    assert generation.start["as_type"] == "generation"
    assert generation.start["model"] == "qwen3:8b"
    assert generation.start["input"] == [
        {"role": "system", "content": "Use the documents."},
        {"role": "user", "content": "How much leave?"},
    ]
    assert generation.start["metadata"] == {"provider": "ollama"}
    assert generation.updates["output"] == "Leave is 20 days"
    assert generation.updates["usage_details"] == {"input": 1, "output": 4}
    assert "completion_start_time" in generation.updates
    assert generation.ended


async def test_a_failure_is_recorded_and_still_raised() -> None:
    wrapper, langfuse = traced(FailingProvider())

    with pytest.raises(ExternalServiceError):
        [_ async for _ in wrapper.stream("s", MESSAGES)]

    [generation] = langfuse.generations
    assert generation.updates["level"] == "ERROR"
    assert generation.updates["output"] == "Leave"
    assert generation.ended


async def test_stopping_halfway_still_ends_the_generation() -> None:
    wrapper, langfuse = traced(FakeLLMProvider(CONFIG, answer="Leave is 20 days"))

    stream = wrapper.stream("s", MESSAGES)
    assert await anext(stream) == "Leave"
    await stream.aclose()

    [generation] = langfuse.generations
    assert generation.updates["output"] == "Leave"
    assert generation.ended


class ClosableProvider:
    """Streams words and notes when it was closed."""

    def __init__(self) -> None:
        self.closed = False

    async def stream(
        self, system: str, messages: Sequence[ChatMessage]
    ) -> AsyncGenerator[str | LLMUsage, None]:
        try:
            for word in ["Leave", " is", " 20", " days"]:
                yield word
        finally:
            self.closed = True


async def test_stopping_the_wrapper_closes_the_adapter_at_once() -> None:
    adapter = ClosableProvider()
    wrapper, _ = traced(adapter)

    stream = wrapper.stream("s", MESSAGES)
    await anext(stream)
    await stream.aclose()

    # Without aclosing() this happens only on a later event-loop tick.
    assert adapter.closed


@pytest.fixture
def fresh_providers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    settings = Settings(_env_file=None)
    monkeypatch.setattr(llm_helper, "get_settings", lambda: settings)
    get_llm_provider.cache_clear()
    yield
    get_llm_provider.cache_clear()


@pytest.mark.usefixtures("fresh_providers")
def test_adapters_are_wrapped_only_when_langfuse_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = get_llm_provider(LLMProviderName.OLLAMA, "qwen3:8b")
    assert isinstance(plain, llm_helper.OllamaProvider)

    get_llm_provider.cache_clear()
    monkeypatch.setattr(langfuse_client, "_client", FakeLangfuse())
    wrapped = get_llm_provider(LLMProviderName.OLLAMA, "qwen3:8b")

    assert isinstance(wrapped, TracedLLMProvider)
    assert isinstance(wrapped.inner, llm_helper.OllamaProvider)
