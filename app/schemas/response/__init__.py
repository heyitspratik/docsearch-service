"""Response schemas.

``common_response.py`` holds the shapes shared by every endpoint; per-feature
responses go in their own ``<feature>_response.py``.
"""

from app.schemas.response.common_response import (
    BaseResponse,
    ErrorDetail,
    ErrorInfo,
    ErrorResponse,
)
from app.schemas.response.document_response import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentStatusResponse,
    DocumentSummaryResponse,
    UploadedFileResponse,
)
from app.schemas.response.evaluation_response import (
    CopyCheck,
    DepthScores,
    EvaluationReport,
    LabelProblem,
    ModeScores,
    RerankerCutoff,
    SimilaritySpread,
)
from app.schemas.response.health_response import (
    ComponentHealth,
    DetailedHealthResponse,
    HealthResponse,
    VersionResponse,
)
from app.schemas.response.llm_model_response import (
    LLMModelListResponse,
    LLMModelResponse,
)
from app.schemas.response.reindex_response import ReadyDocument, ReindexResult
from app.schemas.response.search_response import SearchHitResponse, SearchResponse
from app.schemas.response.user_response import UserResponse

__all__ = [
    "BaseResponse",
    "ComponentHealth",
    "CopyCheck",
    "DepthScores",
    "DetailedHealthResponse",
    "DocumentDeleteResponse",
    "DocumentListResponse",
    "DocumentMetadataResponse",
    "DocumentStatusResponse",
    "DocumentSummaryResponse",
    "ErrorDetail",
    "ErrorInfo",
    "ErrorResponse",
    "EvaluationReport",
    "HealthResponse",
    "LLMModelListResponse",
    "LLMModelResponse",
    "LabelProblem",
    "ModeScores",
    "ReadyDocument",
    "ReindexResult",
    "RerankerCutoff",
    "SearchHitResponse",
    "SearchResponse",
    "SimilaritySpread",
    "UploadedFileResponse",
    "UserResponse",
    "VersionResponse",
]
