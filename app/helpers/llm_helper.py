"""LLM providers: one interface, so Claude, GPT and Ollama all stream the same way."""

from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from datetime import UTC, datetime
from functools import cache
from typing import Literal, Protocol

import anthropic
import openai
from anthropic.types.beta import BetaMessageParam
from langfuse import Langfuse
from openai.types import CompletionUsage, ReasoningEffort
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict

from app.clients.langfuse.client import langfuse_client
from app.constants import (
    ANTHROPIC_EFFORT,
    ANTHROPIC_FALLBACK_BETA,
    OLLAMA_REASONING_EFFORT,
    PLACEHOLDER_API_KEY,
    LLMMessages,
    LLMProviderName,
)
from app.exceptions import ExternalServiceError, LLMRefusalError
from app.log import get_logger
from app.settings import Settings, get_settings

logger = get_logger(__name__)


class ChatMessage(BaseModel):
    """One turn of the conversation sent to the model."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str


class LLMUsage(BaseModel):
    """Tokens one answer cost, reported by the provider."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int
    output_tokens: int


class LLMProvider(Protocol):
    """Streams one answer. A real adapter in the app, a fake in tests."""

    def stream(
        self, system: str, messages: Sequence[ChatMessage]
    ) -> AsyncGenerator[str | LLMUsage, None]:
        """Text pieces as they arrive, then one ``LLMUsage`` as the last item."""
        ...


class ProviderConfig(BaseModel):
    """Everything an adapter needs to talk to one model."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    #: None for providers that need no key, such as Ollama.
    api_key: str | None
    #: None means the SDK's own URL (api.anthropic.com, api.openai.com).
    base_url: str | None
    timeout: float
    max_output_tokens: int


class AnthropicProvider:
    """Claude through Anthropic's Messages API."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._client = anthropic.AsyncAnthropic(
            api_key=config.api_key, base_url=config.base_url, timeout=config.timeout
        )

    async def stream(
        self, system: str, messages: Sequence[ChatMessage]
    ) -> AsyncGenerator[str | LLMUsage, None]:
        """Claude's text pieces, then its token counts.

        Raises:
            LLMRefusalError: Claude, and the fallback model, declined to answer.
            ExternalServiceError: The API call failed.
        """
        claude: list[BetaMessageParam] = []
        for message in messages:
            if message.role == "user":
                claude.append({"role": "user", "content": message.content})
            else:
                claude.append({"role": "assistant", "content": message.content})
        try:
            async with self._client.beta.messages.stream(
                model=self.config.model_id,
                max_tokens=self.config.max_output_tokens,
                system=system,
                messages=claude,
                output_config={"effort": ANTHROPIC_EFFORT},
                # A declined request is retried on a fallback model in the same call.
                betas=[ANTHROPIC_FALLBACK_BETA],
                fallbacks="default",
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        except anthropic.APIError as error:
            raise _provider_failed(LLMProviderName.ANTHROPIC, error) from error
        if final.stop_reason == "refusal":
            raise LLMRefusalError
        yield LLMUsage(
            input_tokens=final.usage.input_tokens,
            output_tokens=final.usage.output_tokens,
        )


class OpenAICompatibleProvider:
    """GPT, or any server that speaks OpenAI's Chat Completions format."""

    #: Ollama reads only ``max_tokens``; OpenAI's current models reject it.
    uses_max_tokens = False
    reasoning_effort: ReasoningEffort = None
    provider_name = LLMProviderName.OPENAI

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._client = openai.AsyncOpenAI(
            api_key=config.api_key or PLACEHOLDER_API_KEY,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    async def stream(
        self, system: str, messages: Sequence[ChatMessage]
    ) -> AsyncGenerator[str | LLMUsage, None]:
        """The model's text pieces, then its token counts.

        Raises:
            LLMRefusalError: The model declined to answer.
            ExternalServiceError: The API call failed.
        """
        limit = self.config.max_output_tokens
        chat: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
        for message in messages:
            if message.role == "user":
                chat.append({"role": "user", "content": message.content})
            else:
                chat.append({"role": "assistant", "content": message.content})
        usage: CompletionUsage | None = None
        try:
            stream = await self._client.chat.completions.create(
                model=self.config.model_id,
                messages=chat,
                stream=True,
                stream_options={"include_usage": True},
                max_tokens=limit if self.uses_max_tokens else openai.omit,
                max_completion_tokens=openai.omit if self.uses_max_tokens else limit,
                reasoning_effort=self.reasoning_effort or openai.omit,
            )
            # Closes the connection when the answer is stopped, so the model stops too.
            async with stream:
                async for chunk in stream:
                    if chunk.usage:
                        usage = chunk.usage
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.refusal:
                        raise LLMRefusalError
                    if delta.content:
                        yield delta.content
        except openai.APIError as error:
            raise _provider_failed(self.provider_name, error) from error
        yield LLMUsage(
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )


class OllamaProvider(OpenAICompatibleProvider):
    """A local Ollama model: thinking off, and the token limit under its old name."""

    uses_max_tokens = True
    reasoning_effort = OLLAMA_REASONING_EFFORT
    provider_name = LLMProviderName.OLLAMA


class TracedLLMProvider:
    """Any adapter, with each call recorded in Langfuse as one generation."""

    def __init__(
        self,
        inner: LLMProvider,
        langfuse: Langfuse,
        provider: LLMProviderName,
        model_id: str,
    ) -> None:
        self.inner = inner
        self._langfuse = langfuse
        self._provider = provider
        self._model_id = model_id

    async def stream(
        self, system: str, messages: Sequence[ChatMessage]
    ) -> AsyncGenerator[str | LLMUsage, None]:
        """The inner adapter's stream, unchanged; Langfuse gets a copy."""
        generation = self._langfuse.start_observation(
            name="llm-call",
            as_type="generation",
            model=self._model_id,
            input=[
                {"role": "system", "content": system},
                *(message.model_dump() for message in messages),
            ],
            metadata={"provider": self._provider},
        )
        pieces: list[str] = []
        try:
            # Closing this wrapper closes the adapter at once, not on a later tick.
            async with aclosing(self.inner.stream(system, messages)) as inner:
                async for item in inner:
                    if isinstance(item, LLMUsage):
                        generation.update(
                            usage_details={
                                "input": item.input_tokens,
                                "output": item.output_tokens,
                            }
                        )
                    else:
                        if not pieces:
                            # Langfuse shows the wait for the first words from this.
                            generation.update(completion_start_time=datetime.now(UTC))
                        pieces.append(item)
                    yield item
        except Exception as error:
            generation.update(level="ERROR", status_message=str(error))
            raise
        finally:
            # Also runs when the user stops the answer halfway.
            generation.update(output="".join(pieces))
            generation.end()


def _provider_failed(
    provider: LLMProviderName, error: Exception
) -> ExternalServiceError:
    """Log the SDK's error and return the one the app shows instead."""
    logger.warning(f"LLM call to {provider} failed: {error!r}")
    return ExternalServiceError(LLMMessages.PROVIDER_FAILED.format(provider=provider))


ProviderFactory = Callable[[ProviderConfig], LLMProvider]

#: Adding an API format is one entry here.
LLM_ADAPTERS: dict[LLMProviderName, ProviderFactory] = {
    LLMProviderName.ANTHROPIC: AnthropicProvider,
    LLMProviderName.OPENAI: OpenAICompatibleProvider,
    LLMProviderName.OLLAMA: OllamaProvider,
}

#: Providers that run without an API key.
KEYLESS_PROVIDERS = frozenset({LLMProviderName.OLLAMA})


def provider_api_key(provider: LLMProviderName, settings: Settings) -> str | None:
    """The provider's key from settings; None when unset or not needed."""
    keys = {
        LLMProviderName.ANTHROPIC: settings.LLM_ANTHROPIC_API_KEY,
        LLMProviderName.OPENAI: settings.LLM_OPENAI_API_KEY,
    }
    return keys.get(provider) or None


def default_base_url(provider: LLMProviderName, settings: Settings) -> str | None:
    """Where a row with an empty ``base_url`` is sent; None means the SDK default."""
    if provider is LLMProviderName.OLLAMA:
        return settings.LLM_OLLAMA_BASE_URL
    return None


def is_provider_usable(provider: LLMProviderName, settings: Settings) -> bool:
    """True when the provider has an adapter and, if it needs one, a key."""
    if provider not in LLM_ADAPTERS:
        return False
    return (
        provider in KEYLESS_PROVIDERS
        or provider_api_key(provider, settings) is not None
    )


@cache
def get_llm_provider(
    provider: LLMProviderName, model_id: str, base_url: str | None = None
) -> LLMProvider:
    """One adapter per model and URL, reused so its HTTP connections are kept.

    Wrapped in ``TracedLLMProvider`` when Langfuse is on.

    Args:
        provider: The ``llm_model`` row's provider.
        model_id: The name the provider's API expects.
        base_url: The row's own URL; None falls back to ``default_base_url``.

    Raises:
        ValueError: No adapter for the provider, or its API key is not set.
    """
    if provider not in LLM_ADAPTERS:
        raise ValueError(
            LLMMessages.NO_ADAPTER.format(
                provider=provider, known=", ".join(LLM_ADAPTERS) or "none"
            )
        )
    settings = get_settings()
    if not is_provider_usable(provider, settings):
        raise ValueError(LLMMessages.NO_API_KEY.format(provider=provider))
    config = ProviderConfig(
        model_id=model_id,
        api_key=provider_api_key(provider, settings),
        base_url=base_url or default_base_url(provider, settings),
        timeout=settings.LLM_TIMEOUT,
        max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
    )
    adapter = LLM_ADAPTERS[provider](config)
    if langfuse_client.is_initialized:
        return TracedLLMProvider(adapter, langfuse_client.client, provider, model_id)
    return adapter
