"""End-to-end test for `wavefix enhance -m melband-denoise --json` (Task C-4).

Runs the CLI through df.cli.main(argv). Skips when the melband-denoise
checkpoint or the roformer research venv is absent -- never downloads.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from df.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT = Path(
    "/home/superbypassudin/.clone/Github/fadhlur-alaudin86/"
    "ultimatevocalremovergui/models/MDX_Net_Models/"
    "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
)
ROFORMER_VENV_PY = REPO_ROOT / "research" / "venvs" / "roformer" / "bin" / "python"

requires_melband = pytest.mark.skipif(
    not CKPT.is_file() or not ROFORMER_VENV_PY.is_file(),
    reason=(
        "melband-denoise e2e requires the checkpoint and the roformer research "
        "venv (research/venvs/roformer/bin/python); neither is downloaded by tests"
    ),
)


def _read_events(stdout: str) -> list:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line:
            events.append(__import__("json").loads(line))
    return events


@requires_melband
def test_melband_denoise_enhance_returns_zero(tmp_path, capsys, monkeypatch):
    """wavefix enhance IN -m melband-denoise --json returns 0 via main()."""
    monkeypatch.setattr(
        "df.cli.resolve_device", lambda spec="cpu": __import__("torch").device("cpu")
    )
    out = tmp_path / "out" / "enhanced.wav"
    rc = main(
        [
            "enhance",
            "assets/noisy_snr0.wav",
            "-o",
            str(out),
            "-m",
            "melband-denoise",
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
