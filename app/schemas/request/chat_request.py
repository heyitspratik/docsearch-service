"""Request models for the chat endpoints."""

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.constants import (
    CHAT_PAGE_SIZE,
    CHAT_TITLE_MAX_LENGTH,
    MESSAGE_PAGE_SIZE,
    PAGE_SIZE_MAX,
)

ChatTitle = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=CHAT_TITLE_MAX_LENGTH
    ),
]


class ChatCreateRequest(BaseModel):
    """Body of ``POST /chats``."""

    model_config = ConfigDict(extra="forbid")

    model_uuid: UUID = Field(description="The model picked in the dropdown (/models)")
    document_uuids: list[UUID] = Field(
        default_factory=list,
        description="Limit answers to these of your documents; empty means all",
    )


class ChatRenameRequest(BaseModel):
    """Body of ``PATCH /chats/{chat_uuid}``."""

    model_config = ConfigDict(extra="forbid")

    title: ChatTitle


class ChatListRequest(BaseModel):
    """Body of ``POST /chats/list``."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=CHAT_PAGE_SIZE, ge=1, le=PAGE_SIZE_MAX)
    offset: int = Field(default=0, ge=0, description="Chats to skip, for later pages")


class ChatMessagesRequest(BaseModel):
    """Body of ``POST /chats/{chat_uuid}/messages``."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=MESSAGE_PAGE_SIZE, ge=1, le=PAGE_SIZE_MAX)
    before: datetime | None = Field(
        default=None,
        description="Only messages older than this; send the oldest one shown",
    )
