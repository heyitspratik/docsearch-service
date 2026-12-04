"""GET /models against a real Postgres (see ``db_session``)."""

from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.database.dependency import get_db
from app.constants import LLMProviderName
from app.db.models import LLMModel
from app.helpers import AuthenticatedUser, get_current_user
from app.services import llm_model_service
from app.settings import Settings

pytestmark = pytest.mark.integration

URL = "/api/v1/models"
USER = AuthenticatedUser(id="user-1", username="demo")


def use_keys(monkeypatch: pytest.MonkeyPatch, **keys: str) -> None:
    """The service sees only these LLM keys; the local .env is ignored."""
    settings = Settings(_env_file=None, **keys)  # type: ignore[arg-type]
    monkeypatch.setattr(llm_model_service, "get_settings", lambda: settings)


@pytest.fixture
async def models_app(app: FastAPI, db_session: AsyncSession) -> FastAPI:
    """The app with a fixed user, the test session and known rows."""

    async def test_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = test_db
    app.dependency_overrides[get_current_user] = lambda: USER
    # The migration's seed rows are replaced; the rollback brings them back.
    await db_session.execute(delete(LLMModel))
    rows = [
        (LLMProviderName.ANTHROPIC, "claude-sonnet-5-5", "Claude", True, False, 1),
        (LLMProviderName.OPENAI, "gpt-6.2-astra", "GPT", True, False, 2),
        (LLMProviderName.OLLAMA, "qwen3:8b", "Qwen", True, True, 3),
        (LLMProviderName.OLLAMA, "llama-off", "Switched off", False, False, 4),
    ]
    for provider, model_id, name, enabled, is_default, order in rows:
        db_session.add(
            LLMModel(
                uuid=uuid4(),
                provider=provider,
                model_id=model_id,
                display_name=name,
                enabled=enabled,
                is_default=is_default,
                sort_order=order,
            )
        )
    await db_session.flush()
    return app


def names(response_json: dict[str, object]) -> list[str]:
    payload = response_json["payload"]
    assert isinstance(payload, dict)
    return [model["display_name"] for model in payload["models"]]


@pytest.mark.usefixtures("models_app")
async def test_without_keys_only_ollama_is_listed(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_keys(monkeypatch)

    response = await client.get(URL)

    assert response.status_code == 200
    assert names(response.json()) == ["Qwen"]
    model = response.json()["payload"]["models"][0]
    assert model["provider"] == "ollama"
    assert model["model_id"] == "qwen3:8b"
    assert model["is_default"] is True


@pytest.mark.usefixtures("models_app")
async def test_claude_and_gpt_appear_once_their_keys_are_set(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_keys(monkeypatch, LLM_ANTHROPIC_API_KEY="a", LLM_OPENAI_API_KEY="o")

    response = await client.get(URL)

    assert names(response.json()) == ["Claude", "GPT", "Qwen"]


@pytest.mark.usefixtures("models_app")
async def test_only_the_provider_with_a_key_appears(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_keys(monkeypatch, LLM_OPENAI_API_KEY="o")

    response = await client.get(URL)

    assert names(response.json()) == ["GPT", "Qwen"]


@pytest.mark.usefixtures("models_app")
async def test_disabled_rows_are_hidden_even_without_needing_a_key(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_keys(monkeypatch)

    response = await client.get(URL)

    assert "Switched off" not in names(response.json())


async def test_requires_login(client: AsyncClient) -> None:
    response = await client.get(URL)

    assert response.status_code == 401
