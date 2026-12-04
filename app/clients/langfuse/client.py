"""Langfuse client: records each LLM call (prompt, answer, tokens) in Langfuse Cloud."""

import asyncio
from typing import Optional

from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider

from app.constants import LangfuseMessages
from app.settings import get_settings


class LangfuseClient:
    """Singleton Langfuse client; created in :meth:`init_langfuse`, not at import."""

    _instance: Optional["LangfuseClient"] = None
    _client: Langfuse | None = None

    def __new__(cls) -> "LangfuseClient":
        """Create or return the singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def client(self) -> Langfuse:
        """Get the Langfuse client instance."""
        if self._client is None:
            raise RuntimeError(LangfuseMessages.CLIENT_NOT_INITIALIZED)
        return self._client

    @property
    def is_initialized(self) -> bool:
        """True once started, so LLM calls know whether to record themselves."""
        return self._client is not None

    def init_langfuse(self) -> None:
        """Create the client. Sends in the background, so no call waits on it."""
        settings = get_settings()
        self._client = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            base_url=settings.LANGFUSE_HOST,
            environment=settings.APP_ENVIRONMENT,
            # Its own tracer; otherwise it claims the app-wide one Phase 7 sets up.
            tracer_provider=TracerProvider(),
        )

    async def close(self) -> None:
        """Send what is still queued, then stop the client's background thread."""
        if self._client is not None:
            await asyncio.to_thread(self._client.shutdown)
        self._client = None


# Create singleton instance
langfuse_client = LangfuseClient()
