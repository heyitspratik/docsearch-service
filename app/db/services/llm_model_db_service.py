"""Queries on llm_model."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import LLMModel


class LLMModelDBService:
    """Reads ``llm_model`` rows. No business rules here."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_enabled(self) -> Sequence[LLMModel]:
        """Enabled models in dropdown order."""
        result = await self.session.execute(
            select(LLMModel)
            .where(LLMModel.enabled)
            .order_by(LLMModel.sort_order, LLMModel.id)
        )
        return result.scalars().all()

    async def get_enabled(self, model_uuid: UUID) -> LLMModel | None:
        """One enabled model; None when it is unknown or switched off."""
        result = await self.session.execute(
            select(LLMModel).where(LLMModel.uuid == model_uuid, LLMModel.enabled)
        )
        return result.scalar_one_or_none()
