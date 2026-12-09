"""API route definitions.

Versioned from day one: adding ``/v2`` later without a ``/v1`` already in
place means either breaking every existing caller or serving two unlabelled
shapes from the same paths.
"""

from fastapi import APIRouter

from app.controllers.chat_controller import chat_router
from app.controllers.document_controller import document_router
from app.controllers.model_controller import model_router
from app.controllers.search_controller import search_router
from app.controllers.user_controller import user_router

api_router = APIRouter()

v1_router = APIRouter(prefix="/v1")

# Register feature routers on the version they belong to, for example:
#   from app.controllers.document_controller import document_router
#   v1_router.include_router(document_router, prefix="/documents", tags=["Documents"])
v1_router.include_router(user_router, prefix="/users", tags=["Users"])
v1_router.include_router(document_router, prefix="/documents", tags=["Documents"])
v1_router.include_router(search_router, prefix="/documents", tags=["Search"])
v1_router.include_router(model_router, tags=["Models"])
v1_router.include_router(chat_router, tags=["Chats"])

api_router.include_router(v1_router)

__all__ = ["api_router", "v1_router"]
