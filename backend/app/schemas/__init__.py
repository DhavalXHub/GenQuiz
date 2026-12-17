"""
schemas/__init__.py
"""
from .document import (
    DocumentUploadResponse,
    DocumentSummary,
    DocumentDetail,
    TopicInfo,
    ErrorResponse,
)
from .system import HealthResponse, AdapterStatus
from .quiz import (
    QuizGenerateRequest,
    QuizSummaryResponse,
    QuizDetailResponse,
    SSEProgressEvent,
)
from .diagnostic import (
    DiagnosticStartRequest,
    DiagnosticStartResponse,
    DiagnosticSubmitRequest,
    DiagnosticResultResponse,
    TopicScoreRow,
    NextActionRecommendation,
)
from .adaptive import (
    AdaptiveRecommendationsResponse,
    AdaptiveGenerateRequest,
    AdaptiveSubmitRequest,
    AdaptiveProgressResponse,
    AdaptiveSubmitResponse,
    AdaptiveRecommendationTopic,
    DifficultyRecommendation,
    AdaptiveProgressTopicRow,
)
from .assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
)
from .academy import (
    SubjectSummaryResponse,
    SubjectTreeResponse,
    TopicLearnResponse,
    StartSessionRequest,
    QuestionSessionResponse,
    SubmitAttemptRequest,
    SubmitAttemptResponse,
    ToggleBookmarkRequest,
    ToggleBookmarkResponse,
    ResetHistoryRequest,
    ResetHistoryResponse,
    LearnerAnalyticsResponse,
)
