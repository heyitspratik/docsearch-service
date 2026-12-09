"""Search controller: keyword, semantic and hybrid search over your documents."""

from fastapi import APIRouter, status
from fastapi_utils.cbv import cbv

from app.clients.database.dependency import DBSession
from app.clients.qdrant.dependency import VectorStoreDep
from app.clients.redis.dependency import CacheDep
from app.constants import SearchMessages
from app.helpers import CurrentUser
from app.helpers.embedding_helper import DenseEmbedderDep, SparseEmbedderDep
from app.helpers.rerank_helper import RerankerDep
from app.schemas.request import SearchRequest
from app.schemas.response import BaseResponse, ErrorResponses, SearchResponse
from app.services import SearchService

search_router = APIRouter()


@cbv(search_router)
class SearchController:
    """HTTP layer for search; the logic lives in ``SearchService``."""

    @search_router.post(
        "/search",
        response_model=BaseResponse[SearchResponse],
        responses=ErrorResponses.UNAUTHORIZED,
    )
    async def search(
        self,
        request: SearchRequest,
        user: CurrentUser,
        session: DBSession,
        dense: DenseEmbedderDep,
        sparse: SparseEmbedderDep,
        reranker: RerankerDep,
        vectors: VectorStoreDep,
        cache: CacheDep,
    ) -> BaseResponse[SearchResponse]:
        """Search your ``ready`` documents and return the best 5 chunks.

        Returns:
            BaseResponse[SearchResponse]: The hits, best first, and their score kind.
        """
        service = SearchService(session, dense, sparse, reranker, vectors, cache)
        result = await service.search(user, request)
        return BaseResponse(
            message=SearchMessages.RESULTS_FETCHED,
            payload=result,
            status=status.HTTP_200_OK,
        )
