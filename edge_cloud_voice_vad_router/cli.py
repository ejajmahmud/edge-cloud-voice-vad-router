"""CLI entrypoint for edge-cloud-voice-vad-router."""
import argparse
import json
import math
import sys
from typing import List, Optional

from .core import SlaPolicy, TurnContext, VoiceVadRouter


def _synthetic_speech(duration_ms: int, amplitude: float = 0.25, sample_rate: int = 16000) -> List[float]:
    count = (sample_rate * duration_ms) // 1000
    return [amplitude * math.sin(2.0 * math.pi * 240.0 * i / sample_rate) for i in range(count)]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="edge-cloud-voice-vad-router",
        description="Evaluate VAD segmentation and hybrid edge/cloud voice routing under SLA.",
    )
    parser.add_argument("--rtt-ms", type=float, default=42.0, help="Estimated network RTT in ms")
    parser.add_argument("--sla-ms", type=float, default=200.0, help="Max end-to-end latency SLA in ms")
    parser.add_argument("--transcript", default="Turn on kitchen lights", help="Optional transcript hint")
    parser.add_argument("--cloud-tools", action="store_true", help="Require cloud tools")
    parser.add_argument("--privacy-local", action="store_true", help="Force local edge NPU execution")
    parser.add_argument("--silence", action="store_true", help="Simulate silent audio buffer")
    args = parser.parse_args(argv)

    if args.rtt_ms < 0 or args.sla_ms <= 0:
        print(json.dumps({"error": "rtt-ms must be >= 0 and sla-ms must be > 0"}))
        return 1

    samples = [0.0005] * 3200 if args.silence else _synthetic_speech(240)
    router = VoiceVadRouter(sla_policy=SlaPolicy(max_e2e_latency_ms=args.sla_ms))
    decision = router.route_turn(
        samples,
        TurnContext(
            transcript_hint=args.transcript,
            network_rtt_ms=args.rtt_ms,
            requires_cloud_tools=args.cloud_tools,
            privacy_local_only=args.privacy_local,
        ),
    )
    out = {
        "target": decision.target.value,
        "predicted_e2e_ms": decision.predicted_e2e_ms,
        "sla_satisfied": decision.sla_satisfied,
        "complexity_score": decision.complexity_score,
        "total_speech_ms": decision.total_speech_ms,
        "segment_count": len(decision.segments),
        "reason": decision.reason,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
