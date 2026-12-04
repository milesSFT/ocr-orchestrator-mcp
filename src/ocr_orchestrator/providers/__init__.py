"""Black-box OCR provider adapters."""

from ocr_orchestrator.providers.base import (
    CancelResult,
    ChunkOutput,
    OcrProvider,
    PollResult,
    ProbeResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
    SubmitResult,
)
from ocr_orchestrator.providers.mineru_cloud import MineruCloudProvider
from ocr_orchestrator.providers.mineru_tianshu import MineruTianshuProvider
from ocr_orchestrator.providers.mock import MockFaultScript, MockProvider
from ocr_orchestrator.providers.openai_vlm import OpenAiVlmProvider

__all__ = [
    "CancelResult",
    "ChunkOutput",
    "MineruCloudProvider",
    "MineruTianshuProvider",
    "MockFaultScript",
    "MockProvider",
    "OcrProvider",
    "OpenAiVlmProvider",
    "PollResult",
    "ProbeResult",
    "ProviderDefiniteError",
    "ProviderSubmissionUnknownError",
    "SubmitResult",
]
