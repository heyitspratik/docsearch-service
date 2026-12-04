"""Model controller: the LLMs offered in the chat's model dropdown."""

from fastapi import APIRouter, status
from fastapi_utils.cbv import cbv

from app.clients.database.dependency import DBSession
from app.constants import LLMModelMessages
from app.helpers import CurrentUser
from app.schemas.response import BaseResponse, ErrorResponse, LLMModelListResponse
from app.services import LLMModelService

model_router = APIRouter()


@cbv(model_router)
class ModelController:
    """HTTP layer for the models endpoint; the logic lives in ``LLMModelService``."""

    @model_router.get(
        "/models",
        response_model=BaseResponse[LLMModelListResponse],
        responses={status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse}},
    )
    async def list_models(
        self, user: CurrentUser, session: DBSession
    ) -> BaseResponse[LLMModelListResponse]:
        """List the models you can pick now; one without its API key is left out.

        Returns:
            BaseResponse[LLMModelListResponse]: The models, in dropdown order.
        """
        models = await LLMModelService(session).list_models()
        return BaseResponse(
            message=LLMModelMessages.LIST_FETCHED,
            payload=models,
            status=status.HTTP_200_OK,
        )
