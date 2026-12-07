"""Tests for the separation adapters demucs and roformer-sep via SubprocessAdapter.

Skips when the isolated research venv, its runner, or the model weights are
absent. Tests never download packages or weights.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from df.adapters.registry import ModelSpec
from df.adapters.subprocess import SubprocessAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "assets" / "noisy_snr0.wav"  # bundled bench fixture, 48 kHz mono

DEMUCS_VENV = REPO_ROOT / "research" / "venvs" / "demucs" / "bin" / "python"
DEMUCS_RUNNER = REPO_ROOT / "research" / "scripts" / "demucs_runner.py"
# demucs fetches htdemucs into the HF cache on first run; tests require it cached.
DEMUCS_WEIGHTS_CACHE = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--adefossez--HTDemucs"
)

ROFORMER_VENV = REPO_ROOT / "research" / "venvs" / "roformer" / "bin" / "python"
ROFORMER_RUNNER = REPO_ROOT / "research" / "scripts" / "roformer_runner.py"
ROFORMER_CKPT = Path(
    "/home/superbypassudin/.clone/Github/fadhlur-alaudin86/"
    "ultimatevocalremovergui/models/MDX_Net_Models/"
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
)
# Configured stems for model_bs_roformer_ep_317_sdr_12.9755.yaml
# (training.instruments [Vocals, Instrumental], target_instrument Vocals).
ROFORMER_SEP_STEMS = {"Vocals", "Instrumental"}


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


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear-interpolation resample along the time axis (stdlib-free)."""
    if sr_in == sr_out:
        return audio
    n_out = int(round(audio.shape[-1] * sr_out / sr_in))
    x_src = np.linspace(0.0, audio.shape[-1] - 1.0, audio.shape[-1])
    x_dst = np.linspace(0.0, audio.shape[-1] - 1.0, n_out)
    return np.stack([np.interp(x_dst, x_src, channel) for channel in audio], axis=0).astype(
        np.float32, copy=False
    )


def _spec(name: str, task: str, runner: Path, venv_python: Path, weights: str | None) -> ModelSpec:
    return ModelSpec(
        name=name,
        task=task,
        adapter="subprocess",
        weights=weights,
        license="MIT",
        version="1.0.0",
        isolation="subprocess",
        runner=str(runner),
        venv_python=str(venv_python),
    )


requires_demucs = pytest.mark.skipif(
    not DEMUCS_VENV.is_file() or not DEMUCS_RUNNER.is_file() or not DEMUCS_WEIGHTS_CACHE.is_dir(),
    reason=(
        "demucs separation test needs research/venvs/demucs/bin/python "
        "(run research/setup_demucs.sh) and cached htdemucs weights; "
        "tests never download packages or weights"
    ),
)

requires_roformer_sep = pytest.mark.skipif(
    not ROFORMER_VENV.is_file() or not ROFORMER_RUNNER.is_file() or not ROFORMER_CKPT.is_file(),
    reason=(
        "roformer-sep separation test needs research/venvs/roformer/bin/python "
        "(run research/setup_roformer.sh) and the BandSplit ckpt; "
        "tests never download packages or weights"
    ),
)


@requires_demucs
def test_demucs_returns_stems_with_input_length() -> None:
    """demucs returns >= 2 stems (vocals, no_vocals) each input-length on the fixture."""
    audio, _ = _load_fixture_mono()
    adapter = SubprocessAdapter(
        _spec("demucs", "separate", DEMUCS_RUNNER, DEMUCS_VENV, weights=None)
    )
    try:
        adapter.load("cpu")
        stems = adapter.process_chunk(audio)
    finally:
        adapter.close()
    assert isinstance(stems, dict) and len(stems) >= 2
    assert {"vocals", "no_vocals"} <= set(stems)
    for name, stem in stems.items():
        assert stem.ndim == 2 and stem.shape[-1] == audio.shape[-1], (name, stem.shape)
        assert stem.dtype == np.float32


@requires_roformer_sep
def test_roformer_sep_returns_configured_stems() -> None:
    """roformer-sep smoke: returns its configured stems, each input-length.

    Runs on a short smoke segment (the BandSplit ckpt is heavy on CPU) but still
    through the real SubprocessAdapter + runner protocol.
    """
    audio, _ = _load_fixture_mono()
    audio = _resample(audio, 48000, 44100)  # separation ckpts train at 44.1 kHz
    smoke = audio[:, :44100]  # ~1 s at 44.1 kHz
    adapter = SubprocessAdapter(
        _spec(
            "roformer-sep", "separate", ROFORMER_RUNNER, ROFORMER_VENV, weights=str(ROFORMER_CKPT)
        )
    )
    try:
        adapter.load("cpu")
        stems = adapter.process_chunk(smoke)
    finally:
        adapter.close()
    assert isinstance(stems, dict) and set(stems) == ROFORMER_SEP_STEMS
    for name, stem in stems.items():
        assert stem.shape[-1] == smoke.shape[-1], (name, stem.shape)
        assert stem.dtype == np.float32
