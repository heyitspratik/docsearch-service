"""The Langfuse client's start and stop, with no Langfuse server."""

import pytest
from opentelemetry import trace

from app.clients.langfuse import client as langfuse_module
from app.clients.langfuse.client import LangfuseClient
from app.settings import Settings


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> LangfuseClient:
    # Port 9 is closed, so nothing is ever sent.
    settings = Settings(
        _env_file=None,
        LANGFUSE_PUBLIC_KEY="pk-lf-test",
        LANGFUSE_SECRET_KEY="sk-lf-test",
        LANGFUSE_HOST="http://127.0.0.1:9",
    )
    monkeypatch.setattr(langfuse_module, "get_settings", lambda: settings)
    return LangfuseClient()


async def test_starts_and_stops(client: LangfuseClient) -> None:
    assert not client.is_initialized

    client.init_langfuse()
    assert client.is_initialized

    await client.close()
    assert not client.is_initialized


async def test_leaves_the_app_wide_tracer_for_phase_7(client: LangfuseClient) -> None:
    client.init_langfuse()

    # Left unset, Langfuse would have registered its own provider here.
    assert isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider)

    await client.close()


def test_using_it_before_start_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = LangfuseClient().client
