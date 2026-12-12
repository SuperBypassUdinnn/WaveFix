"""Tests for the mossformer2-se-48k subprocess adapter (ClearVoice, 48 kHz).

Skips when the shared research venv, its runner, or the acquired weights are
absent. Tests never download packages or weights.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from df.adapters.registry import ModelSpec
from df.adapters.subprocess import SubprocessAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "assets" / "noisy_snr0.wav"  # bundled bench fixture, 48 kHz mono

CLEARVOICE_VENV = REPO_ROOT / "research" / "venvs" / "shared" / "bin" / "python"
CLEARVOICE_RUNNER = REPO_ROOT / "research" / "scripts" / "clearvoice_runner.py"
CLEARVOICE_WEIGHTS = Path(
    "/home/superbypassudin/.cache/WaveFix/models/mossformer2-se-48k/last_best_checkpoint.pt"
)

# MossFormer2_SE_48K native sample rate, pinned from the ClearVoice inference
# config (sampling_rate: 48000), not assumed.
CLEARVOICE_SR = 48000


def _load_fixture_mono() -> tuple[np.ndarray, int]:
    with wave.open(str(FIXTURE), "rb") as w:
        n_channels = w.getnchannels()
        sample_width = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    if sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:  # pragma: no cover - fixture is PCM16
        raise ValueError(f"unsupported sample width {sample_width}")
    if n_channels > 1:
        data = data.reshape(-1, n_channels)[:, 0]
    return data[None, :], sr  # [1, T]


def _spec(name: str, runner: Path, venv_python: Path, weights: str) -> ModelSpec:
    return ModelSpec(
        name=name,
        task="enhance",
        adapter="subprocess",
        weights=weights,
        license="Apache-2.0",
        version="1.0.0",
        isolation="subprocess",
        runner=str(runner),
        venv_python=str(venv_python),
    )


requires_clearvoice = pytest.mark.skipif(
    not CLEARVOICE_VENV.is_file()
    or not CLEARVOICE_RUNNER.is_file()
    or not CLEARVOICE_WEIGHTS.is_file(),
    reason=(
        "mossformer2-se-48k enhance test needs research/venvs/shared/bin/python "
        "with ClearVoice installed (research/setup_clearvoice.sh), the runner, "
        "and the acquired weights; tests never download packages or weights"
    ),
)


@requires_clearvoice
def test_adapter_chunk_returns_48k_speech_length() -> None:
    """process_chunk returns float32 [C, T] at the native 48 kHz rate with
    input length preserved, through the real SubprocessAdapter + runner."""
    audio, fixture_sr = _load_fixture_mono()
    assert fixture_sr == CLEARVOICE_SR, fixture_sr
    smoke = audio[:, :CLEARVOICE_SR]  # 1 s at 48 kHz
    adapter = SubprocessAdapter(
        _spec("mossformer2-se-48k", CLEARVOICE_RUNNER, CLEARVOICE_VENV, str(CLEARVOICE_WEIGHTS))
    )
    try:
        adapter.load("cpu")
        assert adapter.sample_rate == CLEARVOICE_SR
        enhanced = adapter.process_chunk(smoke)
    finally:
        adapter.close()
    assert isinstance(enhanced, np.ndarray)
    assert enhanced.ndim == 2 and enhanced.shape == smoke.shape, enhanced.shape
    assert enhanced.dtype == np.float32
    assert np.isfinite(enhanced).all()


@requires_clearvoice
def test_cli_enhance_returns_0_and_48k_speech_length(tmp_path: Path) -> None:
    """`wavefix enhance IN -m mossformer2-se-48k --json` exits 0 and writes
    48 kHz finite output matching the input length (speech-length)."""
    from df.cli import main

    audio, _ = _load_fixture_mono()
    out = tmp_path / "enhanced.wav"
    rc = main(
        [
            "enhance",
            str(FIXTURE),
            "-m",
            "mossformer2-se-48k",
            "-o",
            str(out),
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc == 0, rc
    assert out.is_file()
    data, out_sr = sf.read(str(out), dtype="float32")
    assert out_sr == CLEARVOICE_SR, out_sr
    assert data.ndim == 1 and data.shape[0] == audio.shape[-1], (data.shape, audio.shape)
    assert np.isfinite(data).all()
