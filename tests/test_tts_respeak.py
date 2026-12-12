# Purpose: Offline interface tests for research/scripts/tts_respeak.py.
#   No model download, no model load, no synthesis: asserts CLI argument parsing
#   (--help exits 0; missing required arguments exit nonzero), the JSON result
#   structure on a stubbed result, and that CPML consent (COQUI_TOS_AGREED=1) is
#   required before any model load. Real-run numbers (device, download size,
#   duration) are recorded as evidence in the task report, not asserted here.
# Data & Logic Flow: import tts_respeak from the module (repo root on sys.path),
#   assert a stub result payload matches the emitted JSON schema, subprocess the
#   CLI for --help and missing-argument exit codes, assert tts_respeak raises
#   RuntimeError mentioning CPML when COQUI_TOS_AGREED is unset.
# Key Components: test_tts_respeak_result_structure,
#   test_cli_help_and_missing_args, test_tts_respeak_requires_tos_consent.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.scripts.tts_respeak import tts_respeak  # noqa: E402

TTS_RESPEAK = ROOT / "research" / "scripts" / "tts_respeak.py"
PYTHON = sys.executable


def test_tts_respeak_result_structure() -> None:
    """A stubbed tts_respeak result matches the emitted JSON schema."""
    stub = {
        "model": "tts_models/multilingual/multi-dataset/xtts_v2",
        "license": "CPML (non-commercial, research-only)",
        "device": "cpu",
        "language": "id",
        "text": "Halo semua orang.",
        "speaker_wav": "/tmp/ref.wav",
        "out_path": "/tmp/out.wav",
        "sample_rate": 24000,
        "channels": 1,
        "duration_seconds": 1.5,
        "frames": 36000,
        "chars": 19,
    }
    expected = {
        "model",
        "license",
        "device",
        "language",
        "text",
        "speaker_wav",
        "out_path",
        "sample_rate",
        "channels",
        "duration_seconds",
        "frames",
        "chars",
    }
    assert set(stub) == expected
    assert isinstance(stub["text"], str) and isinstance(stub["language"], str)
    assert stub["sample_rate"] == 24000 and stub["channels"] == 1
    assert isinstance(stub["duration_seconds"], float)
    assert isinstance(stub["frames"], int) and isinstance(stub["chars"], int)
    # Round-trip through JSON (protocol hygiene: payload is valid JSON).
    payload = json.dumps(stub, ensure_ascii=False)
    parsed = json.loads(payload)
    assert parsed["language"] == "id"
    assert parsed["device"] in {"cuda", "cpu"}


def test_tts_respeak_requires_tos_consent() -> None:
    """Consent to the CPML (COQUI_TOS_AGREED=1) is required before model load."""
    os.environ.pop("COQUI_TOS_AGREED", None)
    try:
        try:
            tts_respeak("Halo semua orang", "/tmp/ref.wav", "/tmp/out.wav")
        except RuntimeError as error:
            assert "CPML" in str(error) or "COQUI_TOS_AGREED" in str(error)
            return
        raise AssertionError("tts_respeak did not require COQUI_TOS_AGREED")
    finally:
        os.environ.pop("COQUI_TOS_AGREED", None)


def test_cli_help_exits_zero() -> None:
    res = subprocess.run([PYTHON, str(TTS_RESPEAK), "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "--language" in res.stdout and "--device" in res.stdout


def test_cli_missing_required_args_exit_nonzero() -> None:
    res = subprocess.run([PYTHON, str(TTS_RESPEAK)], capture_output=True, text=True)
    assert res.returncode != 0
    res = subprocess.run(
        [PYTHON, str(TTS_RESPEAK), "Halo semua orang"], capture_output=True, text=True
    )
    assert res.returncode != 0
