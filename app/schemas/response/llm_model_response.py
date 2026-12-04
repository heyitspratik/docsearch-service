"""Response models for the models endpoint."""

from uuid import UUID

from pydantic import BaseModel, Field

from app.constants import LLMProviderName


class LLMModelResponse(BaseModel):
    """One model in the chat's dropdown."""

    model_uuid: UUID = Field(description="Send this when asking with this model")
    provider: LLMProviderName
    model_id: str = Field(description="The provider's name for the model")
    display_name: str
    is_default: bool


class LLMModelListResponse(BaseModel):
    """Models a user can pick now, in dropdown order (GET /models)."""

    models: list[LLMModelResponse]
