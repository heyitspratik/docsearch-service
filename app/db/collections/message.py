"""A chat message as stored in MongoDB's ``messages`` collection."""

from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.constants import MessageRole, MessageStatus
from app.db.collections.chat import mongo_now


class Citation(BaseModel):
    """A source an answer cites as ``[number]``."""

    number: int
    document_uuid: UUID
    filename: str
    page_start: int | None = None
    page_end: int | None = None
    snippet: str


class MessageUsage(BaseModel):
    """Tokens one answer cost."""

    input_tokens: int
    output_tokens: int


class MessageRecord(BaseModel):
    """One question or answer; kept apart from the chat so a chat never hits 16 MB."""

    model_config = ConfigDict(populate_by_name=True, use_enum_values=True)

    uuid: UUID = Field(default_factory=uuid4, alias="_id")
    chat_uuid: UUID
    user_uuid: str
    role: MessageRole
    content: str
    status: MessageStatus = MessageStatus.COMPLETE
    citations: list[Citation] = Field(default_factory=list)
    # Assistant messages only: which model answered and what it cost.
    model_uuid: UUID | None = None
    rewritten_query: str | None = None
    usage: MessageUsage | None = None
    latency_ms: int | None = None
    created_at: datetime = Field(default_factory=mongo_now)
