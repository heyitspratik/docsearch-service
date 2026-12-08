"""Chat and message queries against a real MongoDB."""

from datetime import timedelta
from uuid import uuid4

import pytest
from pymongo.asynchronous.database import AsyncDatabase

from app.clients.mongo.client import MongoDocument
from app.constants import MessageRole, MessageStatus, TitleStatus
from app.db.collections import ChatRecord, Citation, MessageRecord, MessageUsage
from app.db.services import ChatDBService, MessageDBService

pytestmark = pytest.mark.integration

ALICE = "alice-sub"
BOB = "bob-sub"


@pytest.fixture
async def chats(mongo_db: AsyncDatabase[MongoDocument]) -> ChatDBService:
    service = ChatDBService(mongo_db)
    await service.ensure_indexes()
    return service


@pytest.fixture
async def messages(mongo_db: AsyncDatabase[MongoDocument]) -> MessageDBService:
    service = MessageDBService(mongo_db)
    await service.ensure_indexes()
    return service


def new_chat(user_uuid: str = ALICE) -> ChatRecord:
    return ChatRecord(user_uuid=user_uuid, model_uuid=uuid4())


async def test_created_chat_reads_back_unchanged(chats: ChatDBService) -> None:
    chat = new_chat()
    chat.tagged_document_uuids = [uuid4()]
    await chats.create_chat(chat)

    assert await chats.get_chat(ALICE, chat.uuid) == chat


async def test_other_users_cannot_read_update_or_delete(chats: ChatDBService) -> None:
    chat = await chats.create_chat(new_chat(ALICE))

    assert await chats.get_chat(BOB, chat.uuid) is None
    assert await chats.update_chat(BOB, chat.uuid, title="hijacked") is None
    assert await chats.delete_chat(BOB, chat.uuid) is False
    assert await chats.get_chat(ALICE, chat.uuid) == chat


async def test_list_is_own_chats_most_recently_active_first(
    chats: ChatDBService,
) -> None:
    older = await chats.create_chat(new_chat())
    newer = await chats.create_chat(new_chat())
    await chats.create_chat(new_chat(BOB))
    # Activity on the older chat moves it to the top.
    await chats.update_chat(ALICE, older.uuid, title="renamed")

    listed = await chats.list_chats(ALICE, limit=10)

    assert [c.uuid for c in listed] == [older.uuid, newer.uuid]
    assert [c.uuid for c in await chats.list_chats(ALICE, limit=1, offset=1)] == [
        newer.uuid
    ]


async def test_update_sets_fields_and_bumps_updated_at(chats: ChatDBService) -> None:
    chat = await chats.create_chat(new_chat())

    updated = await chats.update_chat(
        ALICE, chat.uuid, title="Leave policy", title_status=TitleStatus.READY
    )

    assert updated is not None
    assert updated.title == "Leave policy"
    assert updated.title_status == TitleStatus.READY
    assert updated.updated_at >= chat.updated_at
    assert updated.created_at == chat.created_at


async def test_delete_removes_only_that_chat(chats: ChatDBService) -> None:
    gone = await chats.create_chat(new_chat())
    kept = await chats.create_chat(new_chat())

    assert await chats.delete_chat(ALICE, gone.uuid) is True
    assert await chats.get_chat(ALICE, gone.uuid) is None
    assert await chats.get_chat(ALICE, kept.uuid) == kept


async def test_message_with_citations_reads_back_unchanged(
    messages: MessageDBService,
) -> None:
    answer = MessageRecord(
        chat_uuid=uuid4(),
        user_uuid=ALICE,
        role=MessageRole.ASSISTANT,
        content="Notice is 30 days [1].",
        status=MessageStatus.STOPPED,
        citations=[
            Citation(
                number=1,
                document_uuid=uuid4(),
                filename="handbook.pdf",
                page_start=4,
                page_end=4,
                snippet="thirty days' notice",
            )
        ],
        model_uuid=uuid4(),
        rewritten_query="How long is the notice period?",
        usage=MessageUsage(input_tokens=900, output_tokens=12),
        latency_ms=1450,
    )
    await messages.create_message(answer)

    assert await messages.list_messages(answer.chat_uuid, limit=10) == [answer]


async def test_list_messages_pages_back_from_newest(
    messages: MessageDBService,
) -> None:
    chat_uuid = uuid4()
    first = MessageRecord(
        chat_uuid=chat_uuid, user_uuid=ALICE, role=MessageRole.USER, content="q1"
    )
    saved = []
    for n in range(4):
        message = first.model_copy(
            update={
                "uuid": uuid4(),
                "content": f"m{n}",
                "created_at": first.created_at + timedelta(seconds=n),
            }
        )
        saved.append(await messages.create_message(message))
    await messages.create_message(first.model_copy(update={"chat_uuid": uuid4()}))

    latest = await messages.list_messages(chat_uuid, limit=2)
    earlier = await messages.list_messages(
        chat_uuid, limit=2, before=latest[0].created_at
    )

    assert [m.content for m in latest] == ["m2", "m3"]
    assert [m.content for m in earlier] == ["m0", "m1"]


async def test_delete_messages_leaves_other_chats(messages: MessageDBService) -> None:
    chat_uuid, other_id = uuid4(), uuid4()
    for cid in (chat_uuid, chat_uuid, other_id):
        await messages.create_message(
            MessageRecord(
                chat_uuid=cid, user_uuid=ALICE, role=MessageRole.USER, content="q"
            )
        )

    assert await messages.delete_messages(chat_uuid) == 2
    assert await messages.list_messages(chat_uuid, limit=10) == []
    assert len(await messages.list_messages(other_id, limit=10)) == 1


async def test_ensure_indexes_creates_the_planned_indexes(
    chats: ChatDBService, messages: MessageDBService
) -> None:
    chat_indexes = await chats.collection.index_information()
    message_indexes = await messages.collection.index_information()
    chat_keys = [dict(i["key"]) for i in chat_indexes.values()]
    message_keys = [dict(i["key"]) for i in message_indexes.values()]

    assert {"user_uuid": 1, "updated_at": -1} in chat_keys
    assert {"chat_uuid": 1, "created_at": 1} in message_keys
