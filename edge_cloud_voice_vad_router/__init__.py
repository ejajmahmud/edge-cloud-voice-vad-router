"""Edge Cloud Voice VAD Router: RMS/ZCR VAD segmentation and sub-200ms hybrid turn routing."""
from .core import (
    AudioFrameFeatures,
    RouteTarget,
    RoutingDecision,
    SlaPolicy,
    SpeechSegment,
    TurnContext,
    VadConfig,
    VoiceVadRouter,
    compute_rms,
    compute_zcr,
)

__version__ = "0.1.0"
__all__ = [
    "AudioFrameFeatures",
    "RouteTarget",
    "RoutingDecision",
    "SlaPolicy",
    "SpeechSegment",
    "TurnContext",
    "VadConfig",
    "VoiceVadRouter",
    "compute_rms",
    "compute_zcr",
]
