"""The Anthropic and OpenAI-compatible adapters, with the SDK clients faked."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletionChunk

from app.exceptions import ExternalServiceError, LLMRefusalError
from app.helpers.llm_helper import (
    AnthropicProvider,
    ChatMessage,
    LLMUsage,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderConfig,
)

CONFIG = ProviderConfig(
    model_id="test-model",
    api_key="key",
    base_url=None,
    timeout=5,
    max_output_tokens=300,
)
MESSAGES = [
    ChatMessage(role="user", content="How much leave?"),
    ChatMessage(role="assistant", content="20 days."),
    ChatMessage(role="user", content="And sick leave?"),
]
REQUEST = httpx2.Request("POST", "https://llm.test")


async def collect(stream: AsyncIterator[str | LLMUsage]) -> list[str | LLMUsage]:
    return [item async for item in stream]


# --- Anthropic ---


class FakeClaudeStream:
    """What ``client.beta.messages.stream(...)`` gives inside ``async with``."""

    def __init__(self, pieces: list[str], stop_reason: str) -> None:
        self.pieces = pieces
        self.stop_reason = stop_reason

    async def __aenter__(self) -> "FakeClaudeStream":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    @property
    async def text_stream(self) -> AsyncIterator[str]:
        for piece in self.pieces:
            yield piece

    async def get_final_message(self) -> SimpleNamespace:
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=120, output_tokens=7),
        )


def fake_claude(
    provider: AnthropicProvider,
    pieces: list[str],
    stop_reason: str = "end_turn",
    error: Exception | None = None,
) -> dict[str, Any]:
    """Swap the adapter's client; returns the request it receives."""
    sent: dict[str, Any] = {}

    def stream(**kwargs: Any) -> FakeClaudeStream:
        sent.update(kwargs)
        if error:
            raise error
        return FakeClaudeStream(pieces, stop_reason)

    messages = SimpleNamespace(stream=stream)
    fake = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    provider._client = fake  # type: ignore[assignment]
    return sent


async def test_claude_streams_pieces_then_usage() -> None:
    provider = AnthropicProvider(CONFIG)
    fake_claude(provider, ["Sick", " leave is", " 10 days."])

    items = await collect(provider.stream("Use the documents.", MESSAGES))

    assert items == [
        "Sick",
        " leave is",
        " 10 days.",
        LLMUsage(input_tokens=120, output_tokens=7),
    ]


async def test_claude_gets_system_apart_low_effort_and_fallbacks() -> None:
    provider = AnthropicProvider(CONFIG)
    sent = fake_claude(provider, ["ok"])

    await collect(provider.stream("Use the documents.", MESSAGES))

    assert sent["model"] == "test-model"
    assert sent["max_tokens"] == 300
    assert sent["system"] == "Use the documents."
    assert [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
    assert sent["output_config"] == {"effort": "low"}
    assert sent["fallbacks"] == "default"


async def test_claude_refusal_raises() -> None:
    provider = AnthropicProvider(CONFIG)
    fake_claude(provider, [], stop_reason="refusal")

    with pytest.raises(LLMRefusalError):
        await collect(provider.stream("s", MESSAGES))


async def test_claude_api_error_becomes_an_app_error() -> None:
    provider = AnthropicProvider(CONFIG)
    fake_claude(provider, [], error=anthropic.APIConnectionError(request=REQUEST))

    with pytest.raises(ExternalServiceError, match="anthropic model could not answer"):
        await collect(provider.stream("s", MESSAGES))


# --- OpenAI-compatible (GPT and Ollama) ---


def chunk(
    content: str | None = None,
    refusal: str | None = None,
    usage: tuple[int, int] | None = None,
) -> ChatCompletionChunk:
    """One streamed chunk, as the OpenAI SDK parses it."""
    choices = []
    if content is not None or refusal is not None:
        choices = [
            {"index": 0, "delta": {"content": content, "refusal": refusal}},
        ]
    data: dict[str, Any] = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": choices,
    }
    if usage:
        data["usage"] = {
            "prompt_tokens": usage[0],
            "completion_tokens": usage[1],
            "total_tokens": sum(usage),
        }
    return ChatCompletionChunk.model_validate(data)


class FakeOpenAIStream:
    """What ``create(stream=True)`` returns: chunks, and a connection to close."""

    def __init__(self, chunks: list[ChatCompletionChunk]) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aenter__(self) -> "FakeOpenAIStream":
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    async def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        for item in self.chunks:
            yield item


def fake_openai(
    provider: OpenAICompatibleProvider,
    chunks: list[ChatCompletionChunk],
    error: Exception | None = None,
) -> tuple[dict[str, Any], FakeOpenAIStream]:
    """Swap the adapter's client; returns the request it receives and its stream."""
    sent: dict[str, Any] = {}
    stream = FakeOpenAIStream(chunks)

    async def create(**kwargs: Any) -> FakeOpenAIStream:
        sent.update(kwargs)
        if error:
            raise error
        return stream

    completions = SimpleNamespace(create=create)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider._client = fake  # type: ignore[assignment]
    return sent, stream


ANSWER = [chunk("Sick"), chunk(" leave is 10 days."), chunk(usage=(95, 6))]


async def test_gpt_streams_pieces_then_usage() -> None:
    provider = OpenAICompatibleProvider(CONFIG)
    fake_openai(provider, ANSWER)

    items = await collect(provider.stream("Use the documents.", MESSAGES))

    assert items == [
        "Sick",
        " leave is 10 days.",
        LLMUsage(input_tokens=95, output_tokens=6),
    ]


async def test_gpt_gets_system_first_and_max_completion_tokens() -> None:
    provider = OpenAICompatibleProvider(CONFIG)
    sent, _ = fake_openai(provider, ANSWER)

    await collect(provider.stream("Use the documents.", MESSAGES))

    assert sent["messages"][0] == {"role": "system", "content": "Use the documents."}
    assert [m["role"] for m in sent["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert sent["max_completion_tokens"] == 300
    assert sent["max_tokens"] is openai.omit
    assert sent["reasoning_effort"] is openai.omit
    assert sent["stream_options"] == {"include_usage": True}


async def test_ollama_turns_thinking_off_and_uses_max_tokens() -> None:
    provider = OllamaProvider(CONFIG)
    sent, _ = fake_openai(provider, ANSWER)

    await collect(provider.stream("s", MESSAGES))

    assert sent["reasoning_effort"] == "none"
    assert sent["max_tokens"] == 300
    assert sent["max_completion_tokens"] is openai.omit


async def test_ollama_without_a_key_still_builds_a_client() -> None:
    provider = OllamaProvider(CONFIG.model_copy(update={"api_key": None}))

    assert provider._client.api_key == "no-key"


async def test_gpt_refusal_raises() -> None:
    provider = OpenAICompatibleProvider(CONFIG)
    fake_openai(provider, [chunk(refusal="I can't help with that.")])

    with pytest.raises(LLMRefusalError):
        await collect(provider.stream("s", MESSAGES))


async def test_ollama_api_error_names_ollama() -> None:
    provider = OllamaProvider(CONFIG)
    fake_openai(provider, [], error=openai.APIConnectionError(request=REQUEST))

    with pytest.raises(ExternalServiceError, match="ollama model could not answer"):
        await collect(provider.stream("s", MESSAGES))


async def test_gpt_closes_the_connection_when_the_answer_ends() -> None:
    provider = OpenAICompatibleProvider(CONFIG)
    _, stream = fake_openai(provider, ANSWER)

    await collect(provider.stream("s", MESSAGES))

    assert stream.closed


async def test_stopping_halfway_closes_the_ollama_connection() -> None:
    provider = OllamaProvider(CONFIG)
    _, stream = fake_openai(provider, ANSWER)

    answer = provider.stream("s", MESSAGES)
    assert await anext(answer) == "Sick"
    await answer.aclose()

    # Closed now, so Ollama stops writing the rest.
    assert stream.closed
