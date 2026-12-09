"""Response models for the chat endpoints."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.constants import MessageRole, MessageStatus, TitleStatus


class ChatResponse(BaseModel):
    """One chat, as the sidebar shows it."""

    chat_uuid: UUID
    title: str | None = Field(description="None until the title is written")
    title_status: TitleStatus
    model_uuid: UUID
    document_uuids: list[UUID] = Field(description="Tagged documents; empty means all")
    created_at: datetime
    updated_at: datetime


class ChatListResponse(BaseModel):
    """The caller's chats, most recently active first (POST /chats/list)."""

    chats: list[ChatResponse]


class CitationResponse(BaseModel):
    """A source an answer cites as ``[number]``."""

    number: int
    document_uuid: UUID
    filename: str
    page_start: int | None
    page_end: int | None
    snippet: str


class MessageResponse(BaseModel):
    """One question or answer in a chat."""

    message_uuid: UUID
    role: MessageRole
    content: str
    status: MessageStatus
    citations: list[CitationResponse]
    model_uuid: UUID | None = Field(description="Set on answers: the model used")
    created_at: datetime


class ChatDetailResponse(BaseModel):
    """A chat with one page of its messages (POST /chats/{chat_uuid}/messages)."""

    chat: ChatResponse
    messages: list[MessageResponse] = Field(description="Oldest first")
    has_more: bool = Field(
        description="Older messages exist; ask again with before= the first one's time"
    )


class ChatDeleteResponse(BaseModel):
    """What was deleted."""

    chat_uuid: UUID
    deleted_messages: int
