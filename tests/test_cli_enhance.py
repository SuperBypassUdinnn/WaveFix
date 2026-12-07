"""CLI core tests for `df.cli enhance` (Task 10).

Model-dependent tests carry the same skip-if-weights-absent guard as
tests/test_dfn3_adapter.py and never download. These tests run the CLI
through `df.cli.main(argv)`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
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
def test_happy_path(tmp_path: Path, capsys) -> None:
    out = tmp_path / "out" / "enhanced.wav"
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
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    assert events
    assert events[0]["event"] == "job_started"
    assert events[-1]["event"] == "result_final"
    assert out.exists()
    sidecar = Path(str(out) + ".wavefix.json")
    assert sidecar.exists()
    meta = json.loads(sidecar.read_text("utf-8"))
    assert meta["device_effective"] == "cpu"


@requires_weights
def test_unknown_model_returns_3(tmp_path: Path, capsys) -> None:
    out = tmp_path / "enhanced.wav"
    rc = main(
        [
            "enhance",
            "assets/noisy_snr0.wav",
            "-o",
            str(out),
            "-m",
            "NoSuchModel",
            "--json",
            "--device",
            "cpu",
        ]
    )
    assert rc == 3
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert "ERR_MODEL" in text
    assert "NoSuchModel" in text


@requires_weights
def test_missing_input_returns_4(tmp_path: Path, capsys) -> None:
    out = tmp_path / "enhanced.wav"
    rc = main(
        [
            "enhance",
            "assets/does_not_exist.wav",
            "-o",
            str(out),
            "-m",
            "DeepFilterNet3",
            "--json",
            "--device",
            "cpu",
        ]
    )
    assert rc == 4
    captured = capsys.readouterr()
    assert "ERR_IO" in captured.out + captured.err


def test_output_parent_read_only_returns_4(tmp_path: Path, capsys) -> None:
    readonly_dir = tmp_path / "ro"
    readonly_dir.mkdir()
    readonly_dir.chmod(0o500)
    out = readonly_dir / "sub" / "enhanced.wav"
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
        ]
    )
    assert rc == 4
    captured = capsys.readouterr()
    assert "ERR_IO" in captured.out + captured.err
    assert str(out) in captured.out + captured.err


def test_no_args_returns_2(capsys) -> None:
    assert main([]) == 2


def test_device_load_failure_returns_3(tmp_path: Path, capsys, monkeypatch) -> None:
    """CUDA+CPU load failure surfaces as ERR_DEVICE (exit 3), not a raw traceback.

    No weights guard: the fake adapter never loads, so ensure_weights only has to
    resolve an existing bundled-model cache entry.
    """

    class _FailingAdapter:
        def load(self, device):
            raise RuntimeError("boom")

        def close(self):
            pass

    monkeypatch.setattr("df.cli._build_adapter", lambda spec, args: _FailingAdapter())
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
        ]
    )
    assert rc == 3
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    assert any(e.get("event") == "error" and e.get("code") == "ERR_DEVICE" for e in events)


@requires_weights
def test_cuda_oom_falls_back_to_cpu(tmp_path: Path, capsys, monkeypatch) -> None:
    """CUDA OOM during processing falls back to cpu with a warning event."""
    from df.adapters.dfn3 import DFN3Adapter

    monkeypatch.setattr("df.cli.resolve_device", lambda spec="auto": torch.device("cuda"))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    real_process_chunk = DFN3Adapter.process_chunk
    calls = {"n": 0}

    def flaky_process_chunk(self, chunk):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.cuda.OutOfMemoryError()
        return real_process_chunk(self, chunk)

    monkeypatch.setattr(DFN3Adapter, "process_chunk", flaky_process_chunk)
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
            "cuda",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    warnings = [e for e in events if e.get("event") == "warning"]
    assert any(w.get("code") == "WARN_DEVICE_FALLBACK" for w in warnings)
    final = events[-1]
    assert final["event"] == "result_final"
    assert final["device_effective"] == "cpu"
    assert out.exists()
