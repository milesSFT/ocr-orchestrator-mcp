"""Black-box OCR provider abstractions and implementations."""

from .base import (
    ChunkOutput,
    OcrProvider,
    PollResult,
    ProbeResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
    SubmitResult,
)
from .mineru_tianshu import MineruTianshuProvider
from .mock import MockProvider

__all__ = [
    "ChunkOutput",
    "MineruTianshuProvider",
    "MockProvider",
    "OcrProvider",
    "PollResult",
    "ProbeResult",
    "ProviderDefiniteError",
    "ProviderSubmissionUnknownError",
    "SubmitResult",
]
