"""The LLM provider interface and registry."""

from collections.abc import Iterator

import pytest

from app.constants import LLMProviderName
from app.helpers import llm_helper
from app.helpers.llm_helper import (
    ChatMessage,
    LLMProvider,
    LLMUsage,
    get_llm_provider,
    is_provider_usable,
)
from app.settings import Settings
from tests.fakes import FakeLLMProvider

OLLAMA_URL = "http://ollama.test:11434/v1"


def make_settings(**values: str) -> Settings:
    """Settings with only the LLM values a test sets; the local .env is ignored."""
    return Settings(_env_file=None, LLM_OLLAMA_BASE_URL=OLLAMA_URL, **values)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def fake_adapters(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every provider builds a ``FakeLLMProvider``; cached adapters are dropped."""
    for provider in LLMProviderName:
        monkeypatch.setitem(llm_helper.LLM_ADAPTERS, provider, FakeLLMProvider)
    get_llm_provider.cache_clear()
    yield
    get_llm_provider.cache_clear()


def use_settings(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    monkeypatch.setattr(llm_helper, "get_settings", lambda: settings)


async def test_fake_streams_text_pieces_then_usage() -> None:
    provider: LLMProvider = FakeLLMProvider(
        llm_helper.ProviderConfig(
            model_id="m", api_key=None, base_url=None, timeout=1, max_output_tokens=10
        ),
        answer="Leave is 20 days",
    )

    items = [
        item
        async for item in provider.stream(
            "system", [ChatMessage(role="user", content="How much leave?")]
        )
    ]

    assert (
        "".join(item for item in items if isinstance(item, str)) == "Leave is 20 days"
    )
    assert items[-1] == LLMUsage(input_tokens=1, output_tokens=4)


@pytest.mark.parametrize(
    ("provider", "settings", "usable"),
    [
        (LLMProviderName.OLLAMA, make_settings(), True),
        (LLMProviderName.ANTHROPIC, make_settings(), False),
        (LLMProviderName.ANTHROPIC, make_settings(LLM_ANTHROPIC_API_KEY=""), False),
        (LLMProviderName.ANTHROPIC, make_settings(LLM_ANTHROPIC_API_KEY="k"), True),
        (LLMProviderName.OPENAI, make_settings(), False),
        (LLMProviderName.OPENAI, make_settings(LLM_OPENAI_API_KEY="k"), True),
    ],
)
def test_providers_without_a_key_are_not_usable(
    provider: LLMProviderName, settings: Settings, usable: bool
) -> None:
    assert is_provider_usable(provider, settings) is usable


def test_provider_without_an_adapter_is_not_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(llm_helper.LLM_ADAPTERS, LLMProviderName.OLLAMA)

    assert not is_provider_usable(LLMProviderName.OLLAMA, make_settings())


def test_ollama_gets_the_settings_url_and_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_settings(monkeypatch, make_settings())

    provider = get_llm_provider(LLMProviderName.OLLAMA, "qwen3:8b")

    assert isinstance(provider, FakeLLMProvider)
    assert provider.config.model_id == "qwen3:8b"
    assert provider.config.base_url == OLLAMA_URL
    assert provider.config.api_key is None


def test_a_row_url_wins_over_the_settings_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_settings(monkeypatch, make_settings())

    provider = get_llm_provider(
        LLMProviderName.OLLAMA, "llama4:70b", "http://gpu.test:11434/v1"
    )

    assert isinstance(provider, FakeLLMProvider)
    assert provider.config.base_url == "http://gpu.test:11434/v1"


def test_anthropic_gets_its_key_and_the_sdk_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_settings(monkeypatch, make_settings(LLM_ANTHROPIC_API_KEY="secret"))

    provider = get_llm_provider(LLMProviderName.ANTHROPIC, "claude-sonnet-5-5")

    assert isinstance(provider, FakeLLMProvider)
    assert provider.config.api_key == "secret"
    assert provider.config.base_url is None


def test_the_same_model_reuses_one_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    use_settings(monkeypatch, make_settings())

    first = get_llm_provider(LLMProviderName.OLLAMA, "qwen3:8b")

    assert get_llm_provider(LLMProviderName.OLLAMA, "qwen3:8b") is first


def test_a_missing_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    use_settings(monkeypatch, make_settings())

    with pytest.raises(ValueError, match="no API key"):
        get_llm_provider(LLMProviderName.OPENAI, "gpt-6.2-astra")


def test_a_missing_adapter_names_the_known_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_settings(monkeypatch, make_settings())
    monkeypatch.delitem(llm_helper.LLM_ADAPTERS, LLMProviderName.OPENAI)

    with pytest.raises(ValueError, match="Known: anthropic, ollama"):
        get_llm_provider(LLMProviderName.OPENAI, "gpt-6.2-astra")
