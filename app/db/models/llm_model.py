"""An LLM offered in the chat's model dropdown."""

from sqlalchemy import Boolean, Enum, Index, Integer, String, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column

from app.constants import LLMProviderName
from app.db.models.base_model import BaseModel


class LLMModel(BaseModel):
    """One model a user can pick; a new model is a new row, not new code."""

    __tablename__ = "llm_model"
    __table_args__ = (
        UniqueConstraint("provider", "model_id"),
        # At most one row can be the default.
        Index(
            "uq_llm_model_is_default",
            "is_default",
            unique=True,
            postgresql_where=text("is_default"),
        ),
    )

    provider: Mapped[LLMProviderName] = mapped_column(
        Enum(
            LLMProviderName,
            native_enum=False,
            length=32,
            values_callable=lambda enum: [member.value for member in enum],
        ),
        nullable=False,
    )
    # The name the provider's API expects, e.g. "qwen3:8b".
    model_id: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Null means the provider's URL from settings.
    base_url: Mapped[str | None] = mapped_column(String(512))
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default=text("true"), nullable=False
    )
    is_default: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), nullable=False
    )
    sort_order: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
