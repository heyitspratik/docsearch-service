"""Queries on MongoDB's ``messages`` collection."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pymongo import ASCENDING, DESCENDING
from pymongo.asynchronous.database import AsyncDatabase

from app.clients.mongo.client import MongoDocument
from app.db.collections import MessageRecord

MESSAGES_COLLECTION = "messages"


class MessageDBService:
    """Reads and writes chat messages. Ownership is checked on the chat first."""

    def __init__(self, database: AsyncDatabase[MongoDocument]) -> None:
        self.collection = database[MESSAGES_COLLECTION]

    async def ensure_indexes(self) -> None:
        """Create the history index; a no-op when it already exists."""
        await self.collection.create_index(
            [("chat_uuid", ASCENDING), ("created_at", ASCENDING)]
        )

    async def create_message(self, message: MessageRecord) -> MessageRecord:
        """Insert a message and return it."""
        await self.collection.insert_one(message.model_dump(by_alias=True))
        return message

    async def list_messages(
        self, chat_uuid: UUID, limit: int, before: datetime | None = None
    ) -> list[MessageRecord]:
        """The latest ``limit`` messages (older than ``before``), oldest first."""
        query: dict[str, Any] = {"chat_uuid": chat_uuid}
        if before is not None:
            query["created_at"] = {"$lt": before}
        cursor = (
            self.collection.find(query)
            .sort([("created_at", DESCENDING), ("_id", DESCENDING)])
            .limit(limit)
        )
        newest_first = [MessageRecord.model_validate(doc) async for doc in cursor]
        return newest_first[::-1]

    async def delete_messages(self, chat_uuid: UUID) -> int:
        """Delete every message of a chat; returns how many went."""
        result = await self.collection.delete_many({"chat_uuid": chat_uuid})
        return result.deleted_count
