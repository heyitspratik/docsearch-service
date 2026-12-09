"""Business logic for chats: create, list, get, rename and delete."""

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from pymongo.asynchronous.database import AsyncDatabase
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.mongo.client import MongoDocument
from app.constants import ChatMessages, TitleStatus
from app.db.collections import ChatRecord, MessageRecord
from app.db.services import ChatDBService, DocumentDBService, MessageDBService
from app.exceptions import NotFoundError, UnprocessableEntityError
from app.helpers import AuthenticatedUser
from app.log import get_logger
from app.schemas.request import ChatCreateRequest
from app.schemas.response import (
    ChatDeleteResponse,
    ChatDetailResponse,
    ChatListResponse,
    ChatResponse,
    CitationResponse,
    MessageResponse,
)
from app.services.llm_model_service import LLMModelService

logger = get_logger(__name__)


class ChatService:
    """Everything the API does with chats; only the owner ever sees one."""

    def __init__(
        self, session: AsyncSession, mongo: AsyncDatabase[MongoDocument]
    ) -> None:
        self.chat_db = ChatDBService(mongo)
        self.message_db = MessageDBService(mongo)
        self.document_db = DocumentDBService(session)
        self.llm_model_service = LLMModelService(session)

    async def create_chat(
        self, user: AuthenticatedUser, request: ChatCreateRequest
    ) -> ChatResponse:
        """Start an empty chat with a usable model and the user's own documents.

        Raises:
            UnprocessableEntityError: The model is not available, or a tagged
                document is not the user's.
        """
        model = await self.llm_model_service.get_usable_model(request.model_uuid)
        document_uuids = await self._own_documents(user, request.document_uuids)
        chat = await self.chat_db.create_chat(
            ChatRecord(
                user_uuid=user.id,
                model_uuid=model.uuid,
                tagged_document_uuids=document_uuids,
            )
        )
        logger.info(f"Chat {chat.uuid} created with model {model.model_id}")
        return self._to_chat_response(chat)

    async def list_chats(
        self, user: AuthenticatedUser, limit: int, offset: int
    ) -> ChatListResponse:
        """The user's chats, most recently active first."""
        chats = await self.chat_db.list_chats(user.id, limit, offset)
        return ChatListResponse(chats=[self._to_chat_response(c) for c in chats])

    async def get_chat(
        self,
        user: AuthenticatedUser,
        chat_uuid: UUID,
        limit: int,
        before: datetime | None,
    ) -> ChatDetailResponse:
        """A chat with its latest ``limit`` messages (older than ``before``).

        Raises:
            NotFoundError: No such chat for this user.
        """
        chat = await self._get_own_chat(user, chat_uuid)
        # One extra tells whether an older page exists.
        messages = await self.message_db.list_messages(chat.uuid, limit + 1, before)
        has_more = len(messages) > limit
        return ChatDetailResponse(
            chat=self._to_chat_response(chat),
            messages=[self._to_message_response(m) for m in messages[-limit:]],
            has_more=has_more,
        )

    async def rename_chat(
        self, user: AuthenticatedUser, chat_uuid: UUID, title: str
    ) -> ChatResponse:
        """Set the user's own title; the title task will not replace it.

        Raises:
            NotFoundError: No such chat for this user.
        """
        chat = await self.chat_db.update_chat(
            user.id, chat_uuid, title=title, title_status=TitleStatus.READY
        )
        if chat is None:
            raise NotFoundError(ChatMessages.NOT_FOUND)
        return self._to_chat_response(chat)

    async def delete_chat(
        self, user: AuthenticatedUser, chat_uuid: UUID
    ) -> ChatDeleteResponse:
        """Delete a chat, then its messages.

        Raises:
            NotFoundError: No such chat for this user.
        """
        if not await self.chat_db.delete_chat(user.id, chat_uuid):
            raise NotFoundError(ChatMessages.NOT_FOUND)
        # The chat goes first, so a failure here leaves only unreachable messages.
        deleted = await self.message_db.delete_messages(chat_uuid)
        logger.info(f"Chat {chat_uuid} deleted with {deleted} messages")
        return ChatDeleteResponse(chat_uuid=chat_uuid, deleted_messages=deleted)

    async def _get_own_chat(
        self, user: AuthenticatedUser, chat_uuid: UUID
    ) -> ChatRecord:
        chat = await self.chat_db.get_chat(user.id, chat_uuid)
        if chat is None:
            raise NotFoundError(ChatMessages.NOT_FOUND)
        return chat

    async def _own_documents(
        self, user: AuthenticatedUser, document_uuids: Sequence[UUID]
    ) -> list[UUID]:
        """The tags without repeats, if every one is the user's live document."""
        unique = list(dict.fromkeys(document_uuids))
        if not unique:
            return []
        owned = await self.document_db.list_live_uuids(user.id, unique)
        if len(owned) != len(unique):
            raise UnprocessableEntityError(ChatMessages.DOCUMENTS_NOT_FOUND)
        return unique

    @staticmethod
    def _to_chat_response(chat: ChatRecord) -> ChatResponse:
        return ChatResponse(
            chat_uuid=chat.uuid,
            title=chat.title,
            title_status=chat.title_status,
            model_uuid=chat.model_uuid,
            document_uuids=chat.tagged_document_uuids,
            created_at=chat.created_at,
            updated_at=chat.updated_at,
        )

    @staticmethod
    def _to_message_response(message: MessageRecord) -> MessageResponse:
        return MessageResponse(
            message_uuid=message.uuid,
            role=message.role,
            content=message.content,
            status=message.status,
            citations=[
                CitationResponse.model_validate(c.model_dump())
                for c in message.citations
            ],
            model_uuid=message.model_uuid,
            created_at=message.created_at,
        )
