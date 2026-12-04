"""Black-box OCR provider abstractions and implementations."""

from .base import (
    CancelResult,
    ChunkOutput,
    OcrProvider,
    PollResult,
    ProbeResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
    SubmitResult,
)
from .mineru_cloud import MineruCloudProvider
from .mineru_tianshu import MineruTianshuProvider
from .mock import MockProvider

__all__ = [
    "CancelResult",
    "ChunkOutput",
    "MineruCloudProvider",
    "MineruTianshuProvider",
    "MockProvider",
    "OcrProvider",
    "PollResult",
    "ProbeResult",
    "ProviderDefiniteError",
    "ProviderSubmissionUnknownError",
    "SubmitResult",
]
