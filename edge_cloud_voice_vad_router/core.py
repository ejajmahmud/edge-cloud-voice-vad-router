"""Core RMS/ZCR voice activity detection and hybrid edge/cloud SLA routing."""
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence


class RouteTarget(str, Enum):
    EDGE_NPU = "edge_npu"
    CLOUD_FRONTIER = "cloud_frontier"
    SILENCE_SKIP = "silence_skip"


@dataclass(frozen=True)
class VadConfig:
    """Frame-level energy and zero-crossing-rate VAD configuration."""

    sample_rate_hz: int = 16000
    frame_ms: int = 20
    rms_threshold: float = 0.025
    zcr_min: float = 0.01
    zcr_max: float = 0.45
    hangover_frames: int = 2
    min_speech_frames: int = 2

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0 or self.frame_ms <= 0:
            raise ValueError("sample_rate_hz and frame_ms must be positive")
        if self.rms_threshold < 0:
            raise ValueError("rms_threshold must be non-negative")
        if not (0.0 <= self.zcr_min <= self.zcr_max <= 1.0):
            raise ValueError("zcr bounds must satisfy 0 <= zcr_min <= zcr_max <= 1")


@dataclass(frozen=True)
class SlaPolicy:
    """Latency SLA thresholds for edge NPU vs. cloud frontier routing."""

    max_e2e_latency_ms: float = 200.0
    edge_npu_ttft_ms: float = 38.0
    edge_audio_prep_ms: float = 12.0
    cloud_base_ttft_ms: float = 85.0
    rtt_safety_margin_ms: float = 15.0
    max_edge_complexity: float = 0.55
    edge_confidence_floor: float = 0.70


@dataclass(frozen=True)
class AudioFrameFeatures:
    """Extracted acoustic features for one audio frame."""

    frame_index: int
    rms: float
    zcr: float
    is_speech: bool


@dataclass(frozen=True)
class SpeechSegment:
    """Contiguous active speech region detected by VAD."""

    start_ms: float
    end_ms: float
    duration_ms: float
    mean_rms: float
    mean_zcr: float
    frame_count: int


@dataclass(frozen=True)
class TurnContext:
    """Contextual signals for routing a single voice turn."""

    transcript_hint: str = ""
    complexity_score: Optional[float] = None
    network_rtt_ms: float = 40.0
    edge_capability_confidence: float = 0.85
    requires_cloud_tools: bool = False
    privacy_local_only: bool = False


@dataclass(frozen=True)
class RoutingDecision:
    """Final routing target, predicted latency, and SLA verdict."""

    target: RouteTarget
    predicted_e2e_ms: float
    sla_satisfied: bool
    complexity_score: float
    reason: str
    segments: List[SpeechSegment] = field(default_factory=list)
    total_speech_ms: float = 0.0


_COMPLEX_KEYWORDS = frozenset(
    {
        "analyze", "compare", "summarize", "explain", "architecture", "debug",
        "sql", "refactor", "calculate", "forecast", "schedule", "email",
        "search", "translate", "synthesize", "evaluate",
    }
)


def compute_rms(samples: Sequence[float]) -> float:
    """Computes root-mean-square amplitude over normalized audio samples."""
    if not samples:
        return 0.0
    energy = sum(float(s) * float(s) for s in samples)
    return math.sqrt(energy / len(samples))


def compute_zcr(samples: Sequence[float]) -> float:
    """Computes normalized zero-crossing rate in [0.0, 1.0]."""
    if len(samples) < 2:
        return 0.0
    crossings = 0
    prev = float(samples[0])
    for val in samples[1:]:
        cur = float(val)
        if (prev >= 0.0 > cur) or (prev < 0.0 <= cur):
            crossings += 1
        prev = cur
    return crossings / float(len(samples) - 1)


class VoiceVadRouter:
    """Segments audio with RMS/ZCR VAD and routes voice turns under an SLA policy."""

    def __init__(
        self,
        vad_config: Optional[VadConfig] = None,
        sla_policy: Optional[SlaPolicy] = None,
    ) -> None:
        self.vad_config = vad_config or VadConfig()
        self.sla_policy = sla_policy or SlaPolicy()

    def extract_frame_features(self, samples: Sequence[float]) -> List[AudioFrameFeatures]:
        """Slices samples into fixed-length frames and labels speech frames."""
        frame_len = max(1, (self.vad_config.sample_rate_hz * self.vad_config.frame_ms) // 1000)
        features: List[AudioFrameFeatures] = []
        idx = 0
        for offset in range(0, len(samples), frame_len):
            chunk = samples[offset : offset + frame_len]
            if len(chunk) < max(2, frame_len // 2):
                break
            rms = compute_rms(chunk)
            zcr = compute_zcr(chunk)
            is_speech = (
                rms >= self.vad_config.rms_threshold
                and self.vad_config.zcr_min <= zcr <= self.vad_config.zcr_max
            )
            features.append(AudioFrameFeatures(frame_index=idx, rms=rms, zcr=zcr, is_speech=is_speech))
            idx += 1
        return features

    def segment_audio(self, samples: Sequence[float]) -> List[SpeechSegment]:
        """Detects contiguous speech segments with hangover smoothing."""
        frames = self.extract_frame_features(samples)
        if not frames:
            return []

        segments: List[SpeechSegment] = []
        in_speech = False
        hangover = 0
        seg_frames: List[AudioFrameFeatures] = []

        def _flush() -> None:
            if len(seg_frames) < self.vad_config.min_speech_frames:
                return
            start_ms = seg_frames[0].frame_index * float(self.vad_config.frame_ms)
            end_ms = (seg_frames[-1].frame_index + 1) * float(self.vad_config.frame_ms)
            mean_rms = sum(f.rms for f in seg_frames) / len(seg_frames)
            mean_zcr = sum(f.zcr for f in seg_frames) / len(seg_frames)
            segments.append(
                SpeechSegment(
                    start_ms=round(start_ms, 2),
                    end_ms=round(end_ms, 2),
                    duration_ms=round(end_ms - start_ms, 2),
                    mean_rms=round(mean_rms, 5),
                    mean_zcr=round(mean_zcr, 5),
                    frame_count=len(seg_frames),
                )
            )

        for frame in frames:
            if frame.is_speech:
                in_speech = True
                hangover = self.vad_config.hangover_frames
                seg_frames.append(frame)
            elif in_speech:
                if hangover > 0:
                    hangover -= 1
                    seg_frames.append(frame)
                else:
                    _flush()
                    seg_frames = []
                    in_speech = False
        if seg_frames:
            _flush()
        return segments

    def estimate_complexity(self, transcript_hint: str, total_speech_ms: float) -> float:
        """Scores turn complexity in [0.0, 1.0] from text cues and turn duration."""
        tokens = re.findall(r"[a-zA-Z0-9_]+", transcript_hint.lower())
        word_factor = min(0.45, len(tokens) / 30.0)
        keyword_hits = sum(1 for tok in tokens if tok in _COMPLEX_KEYWORDS)
        keyword_factor = min(0.35, keyword_hits * 0.12)
        duration_factor = min(0.20, max(0.0, (total_speech_ms - 800.0) / 8000.0))
        return round(min(1.0, word_factor + keyword_factor + duration_factor), 4)

    def predict_edge_latency_ms(self) -> float:
        return round(self.sla_policy.edge_npu_ttft_ms + self.sla_policy.edge_audio_prep_ms, 2)

    def predict_cloud_latency_ms(self, network_rtt_ms: float) -> float:
        if network_rtt_ms < 0:
            raise ValueError("network_rtt_ms must be non-negative")
        return round(
            network_rtt_ms + self.sla_policy.cloud_base_ttft_ms + self.sla_policy.rtt_safety_margin_ms,
            2,
        )

    def route_turn(self, samples: Sequence[float], context: Optional[TurnContext] = None) -> RoutingDecision:
        """Runs VAD segmentation and chooses edge NPU, cloud frontier, or silence skip."""
        ctx = context or TurnContext()
        if ctx.network_rtt_ms < 0:
            raise ValueError("network_rtt_ms must be non-negative")

        segments = self.segment_audio(samples)
        total_speech_ms = round(sum(seg.duration_ms for seg in segments), 2)
        if not segments:
            return RoutingDecision(
                target=RouteTarget.SILENCE_SKIP,
                predicted_e2e_ms=0.0,
                sla_satisfied=True,
                complexity_score=0.0,
                reason="No active speech frames above RMS/ZCR VAD thresholds",
                segments=[],
                total_speech_ms=0.0,
            )

        complexity = (
            float(ctx.complexity_score)
            if ctx.complexity_score is not None
            else self.estimate_complexity(ctx.transcript_hint, total_speech_ms)
        )
        edge_ms = self.predict_edge_latency_ms()
        cloud_ms = self.predict_cloud_latency_ms(ctx.network_rtt_ms)
        sla = self.sla_policy.max_e2e_latency_ms

        if ctx.privacy_local_only:
            return RoutingDecision(
                target=RouteTarget.EDGE_NPU,
                predicted_e2e_ms=edge_ms,
                sla_satisfied=edge_ms <= sla,
                complexity_score=complexity,
                reason="Local-only privacy policy mandates edge NPU execution",
                segments=segments,
                total_speech_ms=total_speech_ms,
            )

        wants_cloud = (
            ctx.requires_cloud_tools
            or complexity > self.sla_policy.max_edge_complexity
            or ctx.edge_capability_confidence < self.sla_policy.edge_confidence_floor
        )

        if wants_cloud:
            if cloud_ms <= sla:
                return RoutingDecision(
                    target=RouteTarget.CLOUD_FRONTIER,
                    predicted_e2e_ms=cloud_ms,
                    sla_satisfied=True,
                    complexity_score=complexity,
                    reason="Complex/tool turn routed to cloud frontier within SLA",
                    segments=segments,
                    total_speech_ms=total_speech_ms,
                )
            if ctx.requires_cloud_tools:
                return RoutingDecision(
                    target=RouteTarget.CLOUD_FRONTIER,
                    predicted_e2e_ms=cloud_ms,
                    sla_satisfied=False,
                    complexity_score=complexity,
                    reason="Mandatory cloud tools force cloud frontier despite SLA breach",
                    segments=segments,
                    total_speech_ms=total_speech_ms,
                )
            return RoutingDecision(
                target=RouteTarget.EDGE_NPU,
                predicted_e2e_ms=edge_ms,
                sla_satisfied=edge_ms <= sla,
                complexity_score=complexity,
                reason="Cloud latency exceeds SLA budget; falling back to edge NPU",
                segments=segments,
                total_speech_ms=total_speech_ms,
            )

        return RoutingDecision(
            target=RouteTarget.EDGE_NPU,
            predicted_e2e_ms=edge_ms,
            sla_satisfied=edge_ms <= sla,
            complexity_score=complexity,
            reason="Low-complexity turn handled locally on edge NPU",
            segments=segments,
            total_speech_ms=total_speech_ms,
        )
