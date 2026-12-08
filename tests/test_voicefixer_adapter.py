"""End-to-end test for `wavefix enhance -m voicefixer --json` (Task R1.2-a).

Runs the CLI through df.cli.main(argv). Skips when the VoiceFixer research
venv or the cached VoiceFixer weights are absent -- never downloads packages
or weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import wave

from df.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "assets" / "noisy_snr0.wav"  # bundled bench fixture, 48 kHz mono

VOICEFIXER_VENV_PY = REPO_ROOT / "research" / "venvs" / "voicefixer" / "bin" / "python"
# VoiceFixer analysis-module checkpoint, cached at ~/.cache/voicefixer/ on first use.
VOICEFIXER_CKPT = (
    Path.home() / ".cache" / "voicefixer" / "analysis_module" / "checkpoints" / "vf.ckpt"
)

# VoiceFixer's native rate is 44.1 kHz; the CLI boundary (internal) rate is 48 kHz.
BOUNDARY_SR = 48000


def _read_events(stdout: str) -> list:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


requires_voicefixer = pytest.mark.skipif(
    not VOICEFIXER_VENV_PY.is_file() or not VOICEFIXER_CKPT.is_file(),
    reason=(
        "voicefixer e2e requires research/venvs/voicefixer/bin/python "
        "(run research/setup_voicefixer.sh) and the cached VoiceFixer weights "
        "at ~/.cache/voicefixer/analysis_module/checkpoints/vf.ckpt; "
        "tests never download packages or weights"
    ),
)


@pytest.mark.slow
@requires_voicefixer
def test_voicefixer_enhance_returns_zero(tmp_path, capsys) -> None:
    """wavefix enhance IN -m voicefixer --json returns 0 via main().

    The fixture is 48 kHz mono (~10.6 s -> a single 60 s auto chunk), so the
    runner's whole-clip restoration runs on the complete buffer and the output
    is finite speech-length audio at the boundary sample rate.
    """
    out = tmp_path / "out" / "enhanced.wav"
    rc = main(
        [
            "enhance",
            str(FIXTURE),
            "-o",
            str(out),
            "-m",
            "voicefixer",
            "--json",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0, rc
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    assert events
    assert events[0]["event"] == "job_started", events[0]
    assert events[-1]["event"] == "result_final", events[-1]
    assert out.exists(), out

    # Output is finite speech-length audio at the boundary sample rate.
    with wave.open(str(out), "rb") as w:
        sr = w.getframerate()
        frames = w.getnframes()
        channels = w.getnchannels()
        width = w.getsampwidth()
    assert sr == BOUNDARY_SR, sr
    assert frames > 0, frames
    assert channels >= 1 and width in (2, 4), (channels, width)
    raw = wave.open(str(out), "rb").readframes(frames)
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    else:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    if channels > 1:
        data = data.reshape(-1, channels)[:, 0]
    assert np.all(np.isfinite(data)), "non-finite output samples"
    assert data.shape[0] == frames, (data.shape[0], frames)
