"""Queries on MongoDB's ``chats`` collection."""

from typing import Any
from uuid import UUID

from pymongo import ASCENDING, DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.clients.mongo.client import MongoDocument
from app.db.collections import ChatRecord, mongo_now

CHATS_COLLECTION = "chats"


class ChatDBService:
    """Reads and writes chats. Every query is limited to the owner."""

    def __init__(self, database: AsyncDatabase[MongoDocument]) -> None:
        self.collection = database[CHATS_COLLECTION]

    async def ensure_indexes(self) -> None:
        """Create the sidebar index; a no-op when it already exists."""
        await self.collection.create_index(
            [("user_uuid", ASCENDING), ("updated_at", DESCENDING)]
        )

    async def create_chat(self, chat: ChatRecord) -> ChatRecord:
        """Insert a new chat and return it."""
        await self.collection.insert_one(chat.model_dump(by_alias=True))
        return chat

    async def get_chat(self, user_uuid: str, chat_uuid: UUID) -> ChatRecord | None:
        """One chat, only if this user owns it."""
        document = await self.collection.find_one(
            {"_id": chat_uuid, "user_uuid": user_uuid}
        )
        return ChatRecord.model_validate(document) if document else None

    async def list_chats(
        self, user_uuid: str, limit: int, offset: int = 0
    ) -> list[ChatRecord]:
        """A user's chats, most recently active first."""
        cursor = (
            self.collection.find({"user_uuid": user_uuid})
            .sort([("updated_at", DESCENDING), ("_id", DESCENDING)])
            .skip(offset)
            .limit(limit)
        )
        return [ChatRecord.model_validate(document) async for document in cursor]

    async def update_chat(
        self, user_uuid: str, chat_uuid: UUID, **values: Any
    ) -> ChatRecord | None:
        """Set fields on a chat and bump ``updated_at``; None if not the user's."""
        document = await self.collection.find_one_and_update(
            {"_id": chat_uuid, "user_uuid": user_uuid},
            {"$set": {**values, "updated_at": mongo_now()}},
            return_document=True,
        )
        return ChatRecord.model_validate(document) if document else None

    async def delete_chat(self, user_uuid: str, chat_uuid: UUID) -> bool:
        """Delete a chat; False when it is not the user's. Messages stay."""
        result = await self.collection.delete_one(
            {"_id": chat_uuid, "user_uuid": user_uuid}
        )
        return result.deleted_count == 1
