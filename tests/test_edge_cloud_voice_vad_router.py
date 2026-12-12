"""Unit tests for edge-cloud-voice-vad-router."""
import io
import json
import math
import unittest
from contextlib import redirect_stdout

from edge_cloud_voice_vad_router import (
    RouteTarget,
    SlaPolicy,
    TurnContext,
    VadConfig,
    VoiceVadRouter,
    compute_rms,
    compute_zcr,
)
from edge_cloud_voice_vad_router.cli import main


def _tone(duration_ms: int, freq_hz: float = 220.0, amp: float = 0.3, sr: int = 16000):
    n = (sr * duration_ms) // 1000
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]


class TestEdgeCloudVoiceVadRouter(unittest.TestCase):
    def test_silence_routes_to_silence_skip(self) -> None:
        router = VoiceVadRouter()
        quiet = [0.0001] * 3200
        decision = router.route_turn(quiet, TurnContext(transcript_hint=""))
        self.assertEqual(decision.target, RouteTarget.SILENCE_SKIP)
        self.assertEqual(decision.predicted_e2e_ms, 0.0)
        self.assertTrue(decision.sla_satisfied)
        self.assertEqual(decision.segments, [])

    def test_vad_segments_two_utterances_separated_by_pause(self) -> None:
        router = VoiceVadRouter(vad_config=VadConfig(hangover_frames=1, min_speech_frames=2))
        buf = _tone(120) + [0.0] * 1600 + _tone(140)
        segs = router.segment_audio(buf)
        self.assertEqual(len(segs), 2)
        self.assertGreaterEqual(segs[0].duration_ms, 100.0)
        self.assertGreaterEqual(segs[1].duration_ms, 120.0)

    def test_simple_turn_stays_on_edge_npu(self) -> None:
        router = VoiceVadRouter()
        decision = router.route_turn(
            _tone(200),
            TurnContext(transcript_hint="Pause music", network_rtt_ms=30.0),
        )
        self.assertEqual(decision.target, RouteTarget.EDGE_NPU)
        self.assertTrue(decision.sla_satisfied)
        self.assertLess(decision.predicted_e2e_ms, 200.0)

    def test_complex_turn_routes_to_cloud_when_sla_permits(self) -> None:
        router = VoiceVadRouter()
        decision = router.route_turn(
            _tone(300),
            TurnContext(
                transcript_hint="Analyze and compare quarterly forecast then email summary",
                network_rtt_ms=45.0,
            ),
        )
        self.assertEqual(decision.target, RouteTarget.CLOUD_FRONTIER)
        self.assertTrue(decision.sla_satisfied)

    def test_high_rtt_falls_back_to_edge_to_preserve_sla(self) -> None:
        router = VoiceVadRouter(sla_policy=SlaPolicy(max_e2e_latency_ms=200.0))
        decision = router.route_turn(
            _tone(300),
            TurnContext(
                transcript_hint="Analyze and compare quarterly forecast",
                complexity_score=0.85,
                network_rtt_ms=180.0,
                requires_cloud_tools=False,
            ),
        )
        self.assertEqual(decision.target, RouteTarget.EDGE_NPU)
        self.assertTrue(decision.sla_satisfied)

    def test_privacy_local_only_overrides_cloud_tools(self) -> None:
        router = VoiceVadRouter()
        decision = router.route_turn(
            _tone(200),
            TurnContext(
                transcript_hint="Search medical records",
                requires_cloud_tools=True,
                privacy_local_only=True,
                network_rtt_ms=20.0,
            ),
        )
        self.assertEqual(decision.target, RouteTarget.EDGE_NPU)

    def test_rms_zcr_and_validation_errors(self) -> None:
        self.assertEqual(compute_rms([]), 0.0)
        self.assertEqual(compute_zcr([0.1]), 0.0)
        with self.assertRaises(ValueError):
            VadConfig(sample_rate_hz=0)
        with self.assertRaises(ValueError):
            VoiceVadRouter().route_turn(_tone(100), TurnContext(network_rtt_ms=-5.0))

    def test_cli_main_demo_and_error(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--rtt-ms", "35", "--cloud-tools", "--transcript", "Search docs"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["target"], "cloud_frontier")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--rtt-ms", "-1"]), 1)
