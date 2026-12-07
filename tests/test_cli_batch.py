"""CLI batch/manifest tests for `df.cli enhance` (Task 12).

Model-dependent tests carry the same skip-if-weights-absent guard as
tests/test_cli_enhance.py and never download. These tests run the CLI
through `df.cli.main(argv)`.
"""

from __future__ import annotations

import json
import shutil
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


def _make_wavs(in_dir: Path) -> tuple[Path, Path]:
    """One real fixture wav plus one corrupt `b"junk"` wav."""
    shutil.copy("assets/noisy_snr0.wav", in_dir / "good.wav")
    bad = in_dir / "bad.wav"
    bad.write_bytes(b"junk")
    return in_dir / "good.wav", bad


@requires_weights
def test_batch_input_dir(tmp_path: Path, capsys) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    good, bad = _make_wavs(in_dir)
    out_dir = tmp_path / "out"
    rc = main(
        [
            "enhance",
            "--input-dir",
            str(in_dir),
            "-o",
            str(out_dir),
            "--json",
            "--device",
            "cpu",
        ]
    )
    assert rc == 4
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    started = [e for e in events if e.get("event") == "job_started"]
    finals = [e for e in events if e.get("event") == "result_final"]
    errors = [e for e in events if e.get("event") == "error"]
    assert len(started) == 2
    assert len(finals) == 1
    assert len(errors) == 1
    assert errors[0]["code"] == "ERR_IO"
    assert "file" in errors[0]
    assert Path(str(out_dir / "good_enhanced.wav")).exists()
    assert Path(str(out_dir / "good_enhanced.wav") + ".wavefix.json").exists()
    inputs = {e["input"] for e in started} | {e.get("file") for e in errors}
    assert str(good) in inputs
    assert str(bad) in inputs


@requires_weights
def test_batch_manifest(tmp_path: Path, capsys) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    good, bad = _make_wavs(in_dir)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(["in/good.wav", "in/bad.wav"]))
    out_dir = tmp_path / "out"
    rc = main(
        [
            "enhance",
            "--manifest",
            str(manifest),
            "-o",
            str(out_dir),
            "--json",
            "--device",
            "cpu",
        ]
    )
    assert rc == 4
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    started = [e for e in events if e.get("event") == "job_started"]
    finals = [e for e in events if e.get("event") == "result_final"]
    errors = [e for e in events if e.get("event") == "error"]
    assert len(started) == 2
    assert len(finals) == 1
    assert len(errors) == 1
    assert errors[0]["code"] == "ERR_IO"
    assert "file" in errors[0]
    assert Path(str(out_dir / "good_enhanced.wav")).exists()
    assert Path(str(out_dir / "good_enhanced.wav") + ".wavefix.json").exists()


@requires_weights
def test_batch_all_success_returns_0(tmp_path: Path, capsys) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    shutil.copy("assets/noisy_snr0.wav", in_dir / "a.wav")
    shutil.copy("assets/noisy_snr0.wav", in_dir / "b.wav")
    out_dir = tmp_path / "out"
    rc = main(
        [
            "enhance",
            "--input-dir",
            str(in_dir),
            "-o",
            str(out_dir),
            "--json",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    events = _read_events(captured.out)
    started = [e for e in events if e.get("event") == "job_started"]
    finals = [e for e in events if e.get("event") == "result_final"]
    errors = [e for e in events if e.get("event") == "error"]
    assert len(started) == 2
    assert len(finals) == 2
    assert not errors
    for stem in ("a", "b"):
        assert Path(str(out_dir / f"{stem}_enhanced.wav")).exists()
        assert Path(str(out_dir / f"{stem}_enhanced.wav") + ".wavefix.json").exists()
