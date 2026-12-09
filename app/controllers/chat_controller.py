"""Chat controller: create, list, get, rename and delete chats."""

from uuid import UUID

from fastapi import APIRouter, status
from fastapi_utils.cbv import cbv

from app.clients.database.dependency import DBSession
from app.clients.mongo.dependency import MongoDep
from app.constants import ChatMessages
from app.helpers import CurrentUser
from app.schemas.request import (
    ChatCreateRequest,
    ChatListRequest,
    ChatMessagesRequest,
    ChatRenameRequest,
)
from app.schemas.response import (
    BaseResponse,
    ChatDeleteResponse,
    ChatDetailResponse,
    ChatListResponse,
    ChatResponse,
    ErrorResponses,
)
from app.services import ChatService

chat_router = APIRouter()


@cbv(chat_router)
class ChatController:
    """HTTP layer for chats; the logic lives in ``ChatService``."""

    @chat_router.post(
        "/chats",
        status_code=status.HTTP_201_CREATED,
        response_model=BaseResponse[ChatResponse],
        responses=ErrorResponses.UNPROCESSABLE,
    )
    async def create_chat(
        self,
        request: ChatCreateRequest,
        user: CurrentUser,
        session: DBSession,
        mongo: MongoDep,
    ) -> BaseResponse[ChatResponse]:
        """Start an empty chat; its title is written after the first question.

        Returns:
            BaseResponse[ChatResponse]: The new chat; 422 for an unavailable
            model or a document that is not yours.
        """
        chat = await ChatService(session, mongo).create_chat(user, request)
        return BaseResponse(
            message=ChatMessages.CREATED,
            payload=chat,
            status=status.HTTP_201_CREATED,
        )

    @chat_router.post(
        "/chats/list",
        response_model=BaseResponse[ChatListResponse],
        responses=ErrorResponses.UNAUTHORIZED,
    )
    async def list_chats(
        self,
        request: ChatListRequest,
        user: CurrentUser,
        session: DBSession,
        mongo: MongoDep,
    ) -> BaseResponse[ChatListResponse]:
        """List your chats for the sidebar, most recently active first.

        Returns:
            BaseResponse[ChatListResponse]: One page of chats.
        """
        chats = await ChatService(session, mongo).list_chats(
            user, request.limit, request.offset
        )
        return BaseResponse(
            message=ChatMessages.LIST_FETCHED,
            payload=chats,
            status=status.HTTP_200_OK,
        )

    @chat_router.post(
        "/chats/{chat_uuid}/messages",
        response_model=BaseResponse[ChatDetailResponse],
        responses=ErrorResponses.NOT_FOUND,
    )
    async def get_chat(
        self,
        chat_uuid: UUID,
        request: ChatMessagesRequest,
        user: CurrentUser,
        session: DBSession,
        mongo: MongoDep,
    ) -> BaseResponse[ChatDetailResponse]:
        """One chat with its latest messages; page back with ``before``.

        Returns:
            BaseResponse[ChatDetailResponse]: The chat; 404 if it is not yours.
        """
        detail = await ChatService(session, mongo).get_chat(
            user, chat_uuid, request.limit, request.before
        )
        return BaseResponse(
            message=ChatMessages.FETCHED,
            payload=detail,
            status=status.HTTP_200_OK,
        )

    @chat_router.patch(
        "/chats/{chat_uuid}",
        response_model=BaseResponse[ChatResponse],
        responses=ErrorResponses.NOT_FOUND,
    )
    async def rename_chat(
        self,
        chat_uuid: UUID,
        request: ChatRenameRequest,
        user: CurrentUser,
        session: DBSession,
        mongo: MongoDep,
    ) -> BaseResponse[ChatResponse]:
        """Rename a chat.

        Returns:
            BaseResponse[ChatResponse]: The renamed chat; 404 if it is not yours.
        """
        chat = await ChatService(session, mongo).rename_chat(
            user, chat_uuid, request.title
        )
        return BaseResponse(
            message=ChatMessages.RENAMED,
            payload=chat,
            status=status.HTTP_200_OK,
        )

    @chat_router.delete(
        "/chats/{chat_uuid}",
        response_model=BaseResponse[ChatDeleteResponse],
        responses=ErrorResponses.NOT_FOUND,
    )
    async def delete_chat(
        self, chat_uuid: UUID, user: CurrentUser, session: DBSession, mongo: MongoDep
    ) -> BaseResponse[ChatDeleteResponse]:
        """Delete a chat and all its messages.

        Returns:
            BaseResponse[ChatDeleteResponse]: What was deleted; 404 if not yours.
        """
        result = await ChatService(session, mongo).delete_chat(user, chat_uuid)
        return BaseResponse(
            message=ChatMessages.DELETED,
            payload=result,
            status=status.HTTP_200_OK,
        )
