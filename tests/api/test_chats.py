"""The chat endpoints against a real Postgres and MongoDB."""

from collections.abc import AsyncIterator
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from pymongo.asynchronous.database import AsyncDatabase
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.database.dependency import get_db
from app.clients.mongo.client import MongoDocument
from app.clients.mongo.dependency import get_mongo
from app.constants import DocumentStatus, LLMProviderName, MessageRole
from app.db.collections import ChatRecord, Citation, MessageRecord
from app.db.models import DocumentMaster, LLMModel
from app.db.services import ChatDBService, MessageDBService
from app.helpers import AuthenticatedUser, get_current_user
from app.services import llm_model_service
from app.settings import Settings

pytestmark = pytest.mark.integration

URL = "/api/v1/chats"
LIST_URL = f"{URL}/list"
USER = AuthenticatedUser(id="user-1", username="demo")
OTHER_USER_ID = "user-2"


class Models:
    """The llm_model rows each test starts with."""

    def __init__(self) -> None:
        self.claude = uuid4()
        self.qwen = uuid4()
        self.switched_off = uuid4()


@pytest.fixture
async def models(db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> Models:
    """Claude (no key set), Qwen (keyless) and a switched-off model."""
    keyless = Settings(_env_file=None)
    monkeypatch.setattr(llm_model_service, "get_settings", lambda: keyless)
    await db_session.execute(delete(LLMModel))
    ids = Models()
    rows = [
        (ids.claude, LLMProviderName.ANTHROPIC, "claude", True, False, 1),
        (ids.qwen, LLMProviderName.OLLAMA, "qwen3:8b", True, True, 2),
        (ids.switched_off, LLMProviderName.OLLAMA, "off", False, False, 3),
    ]
    for uuid, provider, model_id, enabled, is_default, order in rows:
        db_session.add(
            LLMModel(
                uuid=uuid,
                provider=provider,
                model_id=model_id,
                display_name=model_id,
                enabled=enabled,
                is_default=is_default,
                sort_order=order,
            )
        )
    await db_session.flush()
    return ids


@pytest.fixture
def chat_app(
    app: FastAPI,
    db_session: AsyncSession,
    mongo_db: AsyncDatabase[MongoDocument],
    models: Models,
) -> FastAPI:
    """The app with a fixed user, the test session and a throwaway MongoDB."""

    async def test_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = test_db
    app.dependency_overrides[get_mongo] = lambda: mongo_db
    app.dependency_overrides[get_current_user] = lambda: USER
    return app


async def add_document(
    session: AsyncSession,
    status: DocumentStatus = DocumentStatus.READY,
    user_uuid: str = USER.id,
) -> UUID:
    document_uuid = uuid4()
    session.add(
        DocumentMaster(
            uuid=document_uuid,
            user_uuid=user_uuid,
            filename="handbook.pdf",
            mime_type="application/pdf",
            size_bytes=1234,
            storage_key=f"documents/{user_uuid}/{document_uuid}/original.pdf",
            status=status,
        )
    )
    await session.flush()
    return document_uuid


async def add_chat(
    mongo_db: AsyncDatabase[MongoDocument], user_uuid: str = USER.id
) -> ChatRecord:
    return await ChatDBService(mongo_db).create_chat(
        ChatRecord(user_uuid=user_uuid, model_uuid=uuid4())
    )


async def add_messages(
    mongo_db: AsyncDatabase[MongoDocument], chat: ChatRecord, count: int
) -> list[MessageRecord]:
    first = MessageRecord(
        chat_uuid=chat.uuid, user_uuid=chat.user_uuid, role=MessageRole.USER, content=""
    )
    saved = []
    for n in range(count):
        message = first.model_copy(
            update={
                "uuid": uuid4(),
                "content": f"m{n}",
                "created_at": first.created_at + timedelta(seconds=n),
            }
        )
        saved.append(await MessageDBService(mongo_db).create_message(message))
    return saved


# --- create ---


@pytest.mark.usefixtures("chat_app")
async def test_create_uses_the_picked_model_even_when_not_the_default(
    client: AsyncClient, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_key = Settings(_env_file=None, LLM_ANTHROPIC_API_KEY="a")  # type: ignore[call-arg]
    monkeypatch.setattr(llm_model_service, "get_settings", lambda: with_key)

    response = await client.post(URL, json={"model_uuid": str(models.claude)})

    assert response.status_code == 201
    chat = response.json()["payload"]
    assert chat["model_uuid"] == str(models.claude)
    assert chat["title"] is None
    assert chat["title_status"] == "pending"
    assert chat["document_uuids"] == []


@pytest.mark.usefixtures("chat_app")
async def test_create_requires_a_model(client: AsyncClient) -> None:
    response = await client.post(URL, json={})

    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0]["field"] == "model_uuid"


@pytest.mark.usefixtures("chat_app")
async def test_created_chat_appears_in_the_list(
    client: AsyncClient, models: Models
) -> None:
    created = (await client.post(URL, json={"model_uuid": str(models.qwen)})).json()

    listed = (await client.post(LIST_URL, json={})).json()["payload"]["chats"]

    assert [c["chat_uuid"] for c in listed] == [created["payload"]["chat_uuid"]]


@pytest.mark.parametrize("model", ["claude", "switched_off", "unknown"])
@pytest.mark.usefixtures("chat_app")
async def test_create_rejects_a_model_not_offered_in_models(
    client: AsyncClient, models: Models, model: str
) -> None:
    model_uuid = getattr(models, model, uuid4())

    response = await client.post(URL, json={"model_uuid": str(model_uuid)})

    assert response.status_code == 422
    assert "not available" in response.json()["message"]


@pytest.mark.usefixtures("chat_app")
async def test_create_tags_own_documents_once_each(
    client: AsyncClient, db_session: AsyncSession, models: Models
) -> None:
    ready = await add_document(db_session)
    queued = await add_document(db_session, DocumentStatus.QUEUED)

    response = await client.post(
        URL,
        json={
            "model_uuid": str(models.qwen),
            "document_uuids": [str(ready), str(queued), str(ready)],
        },
    )

    assert response.status_code == 201
    assert response.json()["payload"]["document_uuids"] == [str(ready), str(queued)]


@pytest.mark.parametrize(
    ("status", "owner"),
    [(DocumentStatus.READY, OTHER_USER_ID), (DocumentStatus.DELETED, USER.id)],
)
@pytest.mark.usefixtures("chat_app")
async def test_create_rejects_documents_not_yours_or_deleted(
    client: AsyncClient,
    db_session: AsyncSession,
    models: Models,
    status: DocumentStatus,
    owner: str,
) -> None:
    mine = await add_document(db_session)
    bad = await add_document(db_session, status, owner)

    response = await client.post(
        URL,
        json={"model_uuid": str(models.qwen), "document_uuids": [str(mine), str(bad)]},
    )

    assert response.status_code == 422
    assert "not yours" in response.json()["message"]


@pytest.mark.usefixtures("chat_app")
async def test_create_rejects_unknown_fields(
    client: AsyncClient, models: Models
) -> None:
    response = await client.post(
        URL, json={"model_uuid": str(models.qwen), "title": "set by the title task"}
    )

    assert response.status_code == 422


# --- list ---


@pytest.mark.usefixtures("chat_app")
async def test_list_shows_own_chats_most_recently_active_first(
    client: AsyncClient, mongo_db: AsyncDatabase[MongoDocument]
) -> None:
    older = await add_chat(mongo_db)
    newer = await add_chat(mongo_db)
    await add_chat(mongo_db, OTHER_USER_ID)
    await client.patch(f"{URL}/{older.uuid}", json={"title": "Back on top"})

    first = (await client.post(LIST_URL, json={"limit": 1})).json()["payload"]["chats"]
    second = (await client.post(LIST_URL, json={"limit": 1, "offset": 1})).json()

    assert [c["chat_uuid"] for c in first] == [str(older.uuid)]
    assert [c["chat_uuid"] for c in second["payload"]["chats"]] == [str(newer.uuid)]


@pytest.mark.parametrize("body", [{"limit": 101}, {"ofset": 30}])
@pytest.mark.usefixtures("chat_app")
async def test_list_rejects_a_bad_or_misspelled_field(
    client: AsyncClient, body: dict[str, int]
) -> None:
    response = await client.post(LIST_URL, json=body)

    assert response.status_code == 422


# --- get ---


@pytest.mark.usefixtures("chat_app")
async def test_get_pages_back_through_messages(
    client: AsyncClient, mongo_db: AsyncDatabase[MongoDocument]
) -> None:
    chat = await add_chat(mongo_db)
    await add_messages(mongo_db, chat, 5)

    latest = (
        await client.post(f"{URL}/{chat.uuid}/messages", json={"limit": 2})
    ).json()
    oldest_shown = latest["payload"]["messages"][0]["created_at"]
    earlier = (
        await client.post(
            f"{URL}/{chat.uuid}/messages", json={"limit": 3, "before": oldest_shown}
        )
    ).json()

    assert [m["content"] for m in latest["payload"]["messages"]] == ["m3", "m4"]
    assert latest["payload"]["has_more"] is True
    assert [m["content"] for m in earlier["payload"]["messages"]] == [
        "m0",
        "m1",
        "m2",
    ]
    assert earlier["payload"]["has_more"] is False


@pytest.mark.usefixtures("chat_app")
async def test_messages_rejects_a_misspelled_field(
    client: AsyncClient, mongo_db: AsyncDatabase[MongoDocument]
) -> None:
    chat = await add_chat(mongo_db)

    response = await client.post(f"{URL}/{chat.uuid}/messages", json={"befor": "x"})

    assert response.status_code == 422


@pytest.mark.usefixtures("chat_app")
async def test_get_returns_an_answer_with_its_citations(
    client: AsyncClient, mongo_db: AsyncDatabase[MongoDocument]
) -> None:
    chat = await add_chat(mongo_db)
    citation = Citation(
        number=1,
        document_uuid=uuid4(),
        filename="handbook.pdf",
        page_start=4,
        page_end=4,
        snippet="thirty days' notice",
    )
    await MessageDBService(mongo_db).create_message(
        MessageRecord(
            chat_uuid=chat.uuid,
            user_uuid=USER.id,
            role=MessageRole.ASSISTANT,
            content="30 days [1].",
            citations=[citation],
            model_uuid=chat.model_uuid,
        )
    )

    response = await client.post(f"{URL}/{chat.uuid}/messages", json={})

    [answer] = response.json()["payload"]["messages"]
    assert answer["role"] == "assistant"
    assert answer["model_uuid"] == str(chat.model_uuid)
    assert answer["citations"][0]["filename"] == "handbook.pdf"
    assert answer["citations"][0]["page_start"] == 4


# --- ownership: get, rename and delete ---


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("post", "/messages", {}),
        ("patch", "", {"title": "mine now"}),
        ("delete", "", None),
    ],
)
@pytest.mark.usefixtures("chat_app")
async def test_another_users_chat_is_not_found(
    client: AsyncClient,
    mongo_db: AsyncDatabase[MongoDocument],
    method: str,
    path: str,
    body: dict[str, str] | None,
) -> None:
    theirs = await add_chat(mongo_db, OTHER_USER_ID)

    response = await client.request(method, f"{URL}/{theirs.uuid}{path}", json=body)

    assert response.status_code == 404
    assert await ChatDBService(mongo_db).get_chat(OTHER_USER_ID, theirs.uuid) == theirs


# --- rename ---


@pytest.mark.usefixtures("chat_app")
async def test_rename_sets_the_title_and_marks_it_ready(
    client: AsyncClient, mongo_db: AsyncDatabase[MongoDocument]
) -> None:
    chat = await add_chat(mongo_db)

    response = await client.patch(
        f"{URL}/{chat.uuid}", json={"title": "  Notice periods  "}
    )

    renamed = response.json()["payload"]
    assert response.status_code == 200
    assert renamed["title"] == "Notice periods"
    assert renamed["title_status"] == "ready"


@pytest.mark.parametrize("title", ["", "   ", "x" * 201])
@pytest.mark.usefixtures("chat_app")
async def test_rename_rejects_an_empty_or_long_title(
    client: AsyncClient, mongo_db: AsyncDatabase[MongoDocument], title: str
) -> None:
    chat = await add_chat(mongo_db)

    response = await client.patch(f"{URL}/{chat.uuid}", json={"title": title})

    assert response.status_code == 422


# --- delete ---


@pytest.mark.usefixtures("chat_app")
async def test_delete_removes_the_chat_and_only_its_messages(
    client: AsyncClient, mongo_db: AsyncDatabase[MongoDocument]
) -> None:
    chat = await add_chat(mongo_db)
    kept = await add_chat(mongo_db)
    await add_messages(mongo_db, chat, 3)
    await add_messages(mongo_db, kept, 1)

    response = await client.delete(f"{URL}/{chat.uuid}")

    assert response.status_code == 200
    assert response.json()["payload"]["deleted_messages"] == 3
    gone = await client.post(f"{URL}/{chat.uuid}/messages", json={})
    assert gone.status_code == 404
    assert len(await MessageDBService(mongo_db).list_messages(kept.uuid, 10)) == 1
