"""A chat as stored in MongoDB's ``chats`` collection."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.constants import TitleStatus


def mongo_now() -> datetime:
    """The current UTC time, cut to milliseconds as MongoDB stores it."""
    now = datetime.now(UTC)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


class ChatRecord(BaseModel):
    """One chat in the sidebar; its messages live in ``messages``."""

    model_config = ConfigDict(populate_by_name=True, use_enum_values=True)

    uuid: UUID = Field(default_factory=uuid4, alias="_id")
    user_uuid: str
    title: str | None = None
    title_status: TitleStatus = TitleStatus.PENDING
    # The llm_model row last used, as /models returns it.
    model_uuid: UUID
    # Documents the next answer is limited to; empty means all of them.
    tagged_document_uuids: list[UUID] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=mongo_now)
    updated_at: datetime = Field(default_factory=mongo_now)
