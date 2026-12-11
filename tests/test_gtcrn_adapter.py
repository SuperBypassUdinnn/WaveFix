"""Tests for the gtcrn subprocess adapter (general-noise, DNS3 lineage).

Skips when the isolated gtcrn research venv, its runner, or the acquired
weights are absent. Tests never download packages or weights.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from df.adapters.registry import ModelSpec
from df.adapters.subprocess import SubprocessAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "assets" / "noisy_snr0.wav"  # bundled bench fixture, 48 kHz mono

GTCRN_VENV = REPO_ROOT / "research" / "venvs" / "shared" / "bin" / "python"
GTCRN_RUNNER = REPO_ROOT / "research" / "scripts" / "gtcrn_runner.py"
GTCRN_WEIGHTS = Path("/home/superbypassudin/.cache/WaveFix/models/gtcrn/model_trained_on_dns3.tar")

# gtcrn's ACTUAL sample rate, pinned from the model (ERB fs=16000; the official
# Xiaobin-Rong/gtcrn infer.py asserts fs == 16000), not assumed.
GTCRN_SR = 16000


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


requires_gtcrn = pytest.mark.skipif(
    not GTCRN_VENV.is_file() or not GTCRN_RUNNER.is_file() or not GTCRN_WEIGHTS.is_file(),
    reason=(
        "gtcrn enhance test needs research/venvs/shared/bin/python "
        "(run research/setup_shared.sh) and the acquired weights; "
        "tests never download packages or weights"
    ),
)


@requires_gtcrn
def test_gtcrn_returns_input_length_at_model_sr() -> None:
    """gtcrn returns a float32 [C,T] enhancement at its 16 kHz sample rate.

    The fixture is resampled 48 kHz -> 16 kHz (mirroring the CLI boundary) and a
    1 s smoke segment is run through the real SubprocessAdapter + runner
    protocol; output must match input length and dtype.
    """
    audio, fixture_sr = _load_fixture_mono()
    assert fixture_sr == 48000, fixture_sr
    audio = _resample(audio, 48000, GTCRN_SR)
    smoke = audio[:, :GTCRN_SR]  # 1 s at 16 kHz
    adapter = SubprocessAdapter(
        _spec("gtcrn", "enhance", GTCRN_RUNNER, GTCRN_VENV, weights=str(GTCRN_WEIGHTS))
    )
    try:
        adapter.load("cpu")
        assert adapter.sample_rate == GTCRN_SR
        enhanced = adapter.process_chunk(smoke)
    finally:
        adapter.close()
    assert isinstance(enhanced, np.ndarray)
    assert enhanced.ndim == 2 and enhanced.shape[-1] == smoke.shape[-1], enhanced.shape
    assert enhanced.dtype == np.float32


@requires_gtcrn
def test_gtcrn_stereo_preserves_channels() -> None:
    """Stereo input is enhanced channel-wise and keeps channel count and length."""
    audio, fixture_sr = _load_fixture_mono()
    audio = _resample(audio, 48000, GTCRN_SR)
    stereo = np.concatenate([audio, audio], axis=0)  # [2, T]
    smoke = stereo[:, :GTCRN_SR]
    adapter = SubprocessAdapter(
        _spec("gtcrn", "enhance", GTCRN_RUNNER, GTCRN_VENV, weights=str(GTCRN_WEIGHTS))
    )
    try:
        adapter.load("cpu")
        enhanced = adapter.process_chunk(smoke)
    finally:
        adapter.close()
    assert enhanced.shape == (2, smoke.shape[-1]), enhanced.shape
    assert enhanced.dtype == np.float32


@requires_gtcrn
def test_gtcrn_upstream_equivalence(tmp_path: Path) -> None:
    """Output of gtcrn_runner via adapter matches direct upstream infer.py output."""
    audio, fixture_sr = _load_fixture_mono()
    audio = _resample(audio, fixture_sr, GTCRN_SR)
    smoke = audio[:, :GTCRN_SR]

    input_npy = tmp_path / "input.npy"
    upstream_npy = tmp_path / "upstream.npy"
    np.save(input_npy, smoke[0])

    code = f"""
import numpy as np
import torch
from third_party.gtcrn import GTCRN

sig = torch.from_numpy(np.load(r"{input_npy}"))
device = torch.device("cpu")
model = GTCRN().eval()
ckpt = torch.load(r"{GTCRN_WEIGHTS}", map_location=device, weights_only=False)
if isinstance(ckpt, dict) and "model" in ckpt:
    ckpt = ckpt["model"]
model.load_state_dict(ckpt)

win = torch.hann_window(512).pow(0.5)
spec_c = torch.stft(sig, 512, 256, 512, win, return_complex=True)
spec_ri = torch.view_as_real(spec_c.contiguous())[None]
with torch.no_grad():
    out_ri = model(spec_ri)[0]
out_c = torch.view_as_complex(out_ri.contiguous())
upstream_enh = torch.istft(out_c, 512, 256, 512, win, length=sig.shape[0]).numpy()
np.save(r"{upstream_npy}", upstream_enh)
"""
    subprocess.run(
        [str(GTCRN_VENV), "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    upstream_enh = np.load(upstream_npy)

    adapter = SubprocessAdapter(
        _spec("gtcrn", "enhance", GTCRN_RUNNER, GTCRN_VENV, weights=str(GTCRN_WEIGHTS))
    )
    try:
        adapter.load("cpu")
        runner_enh = adapter.process_chunk(smoke)
    finally:
        adapter.close()

    np.testing.assert_allclose(runner_enh[0], upstream_enh, rtol=1e-6, atol=1e-6)
