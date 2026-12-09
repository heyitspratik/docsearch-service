"""The LLMs offered in the chat's model dropdown."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.constants import LLMModelMessages
from app.db.models import LLMModel
from app.db.services.llm_model_db_service import LLMModelDBService
from app.exceptions import UnprocessableEntityError
from app.helpers.llm_helper import is_provider_usable
from app.schemas.response import LLMModelListResponse, LLMModelResponse
from app.settings import get_settings


class LLMModelService:
    """Decides which ``llm_model`` rows a user can pick."""

    def __init__(self, session: AsyncSession) -> None:
        self.llm_model_db = LLMModelDBService(session)

    async def list_models(self) -> LLMModelListResponse:
        """Enabled models whose provider is usable; rows without a key are hidden."""
        settings = get_settings()
        rows = await self.llm_model_db.list_enabled()
        return LLMModelListResponse(
            models=[
                LLMModelResponse(
                    model_uuid=row.uuid,
                    provider=row.provider,
                    model_id=row.model_id,
                    display_name=row.display_name,
                    is_default=row.is_default,
                )
                for row in rows
                if is_provider_usable(row.provider, settings)
            ]
        )

    async def get_usable_model(self, model_uuid: UUID) -> LLMModel:
        """The model asked for, if /models offers it now.

        Raises:
            UnprocessableEntityError: Unknown, switched off, or its API key is unset.
        """
        row = await self.llm_model_db.get_enabled(model_uuid)
        if row is None or not is_provider_usable(row.provider, get_settings()):
            raise UnprocessableEntityError(LLMModelMessages.NOT_AVAILABLE)
        return row
