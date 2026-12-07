"""CLI chunk-progress and SIGINT cancellation tests (Task 11).

Model-dependent tests carry the skip-if-weights-absent guard and never
download. Cancellation is exercised by injecting KeyboardInterrupt into the
adapter's process_chunk on the second chunk (same pattern as
tests/test_cli_enhance.py's OOM test).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from df.cli import main


@pytest.fixture(autouse=True)
def _cli_cpu(monkeypatch):
    """Force CPU for every CLI test so they run green on any host."""
    monkeypatch.setattr("df.cli.resolve_device", lambda spec="cpu": torch.device("cpu"))


def _weights_available() -> bool:
    return any(
        Path(path).expanduser().is_dir()
        for path in (
            "~/.cache/WaveFix/DeepFilterNet3",
            "~/.cache/DeepFilterNet/DeepFilterNet3",
        )
    )


requires_weights = pytest.mark.skipif(
    not _weights_available(),
    reason=(
        "DeepFilterNet3 weights not cached in "
        "~/.cache/WaveFix/DeepFilterNet3 or ~/.cache/DeepFilterNet/DeepFilterNet3"
    ),
)


def _read_events(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


@requires_weights
def test_long_wav_emits_chunk_done_events(tmp_path: Path, capsys) -> None:
    """>120 s synthetic wav yields chunk_done events (total_chunks >= 2) and output."""
    sr = 48000
    duration_s = 130
    rng = np.random.default_rng(7)
    audio = np.zeros(sr * duration_s, dtype=np.float32)
    noise_start = int(sr * 5)
    audio[noise_start:] = (0.05 * rng.standard_normal(sr * (duration_s - 5))).astype(np.float32)
    wav = tmp_path / "noisy_long.wav"
    sf.write(wav, audio, sr)

    out = tmp_path / "out" / "enhanced.wav"
    rc = main(
        [
            "enhance",
            str(wav),
            "-o",
            str(out),
            "--json",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    job_started = [e for e in events if e.get("event") == "job_started"]
    assert job_started
    total_chunks = job_started[0]["total_chunks"]
    assert total_chunks >= 2
    chunk_done = [e for e in events if e.get("event") == "chunk_done"]
    assert chunk_done
    assert [e["chunk_index"] for e in chunk_done] == list(range(total_chunks))
    assert out.exists()


@requires_weights
def test_cancel_on_second_chunk(tmp_path: Path, capsys, monkeypatch) -> None:
    """KeyboardInterrupt on chunk 2 -> exit 5, ERR_CANCELLED, no output/sidecar."""
    from df.adapters.dfn3 import DFN3Adapter

    real_process_chunk = DFN3Adapter.process_chunk
    calls = {"n": 0}

    def cancelling_process_chunk(self, chunk):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt()
        return real_process_chunk(self, chunk)

    monkeypatch.setattr(DFN3Adapter, "process_chunk", cancelling_process_chunk)

    out = tmp_path / "enhanced.wav"
    rc = main(
        [
            "enhance",
            "assets/noisy_snr0.wav",
            "-o",
            str(out),
            "-m",
            "DeepFilterNet3",
            "--json",
            "--device",
            "cpu",
            "--chunk",
            "5",
        ]
    )
    assert rc == 5
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    errors = [e for e in events if e.get("event") == "error"]
    assert errors
    assert errors[-1]["code"] == "ERR_CANCELLED"
    assert not out.exists()
    assert not Path(str(out) + ".wavefix.json").exists()
