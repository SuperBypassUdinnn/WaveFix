"""End-to-end checks for the DNSMOS and PESQ metric providers.

The providers' third-party dependencies (onnxruntime, torch, pesq) live in
the isolated ``research/venvs/shared`` venv, never in the main venv.

* When ``research/venvs/shared/bin/python`` is absent, every test here
  skips (unbootstrapped workstation / fully offline runs).
* When present, the providers run through ``tests/metrics_provider_shim.py``
  invoked with the shared research venv's python in a subprocess, so the main venv
  stays dependency-free.

These are marked ``slow`` (ONNX inference plus a one-time model download)
and are skipped by the fast verification gate.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_VENV_PY = REPO_ROOT / "research" / "venvs" / "shared" / "bin" / "python"
SHIM = REPO_ROOT / "tests" / "metrics_provider_shim.py"

SEED = 20261208
DURATION_S = 11  # DNSMOS needs >= ~10 s of audio at 16 kHz
SAMPLES_16K = 16_000 * DURATION_S


pytestmark = pytest.mark.skipif(
    not METRICS_VENV_PY.exists(),
    reason="research/venvs/shared/bin/python missing (run research/setup_shared.sh)",
)


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def _write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm.tobytes())


def _run_shim(
    func: str,
    clean: np.ndarray | None,
    est: np.ndarray | None,
    sr: int | None,
) -> dict:
    args = [str(METRICS_VENV_PY), str(SHIM), func]
    if func != "available":
        assert clean is not None and est is not None and sr is not None
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.wav"
            est_path = Path(tmp) / "est.wav"
            _write_wav(clean_path, clean, sr)
            _write_wav(est_path, est, sr)
            args += [str(clean_path), str(est_path), str(sr)]
            proc = subprocess.run(args, capture_output=True, text=True)
    else:
        proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"shim {func} exited {proc.returncode}:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _audio_pair() -> tuple[np.ndarray, np.ndarray]:
    rng = _rng()
    clean = rng.standard_normal(SAMPLES_16K) * 0.1
    noise = rng.standard_normal(SAMPLES_16K) * 0.01
    return clean, clean + noise


@pytest.mark.slow
def test_dnsmos_score_returns_ovl_in_range() -> None:
    clean, est = _audio_pair()
    result = _run_shim("dnsmos", clean, est, 16_000)
    assert 1.0 <= result["ovl"] <= 5.0


@pytest.mark.slow
def test_dnsmos_score_resamples_non_16k_audio() -> None:
    clean, est = _audio_pair()
    result = _run_shim("dnsmos", clean[::2], est[::2], 8_000)
    assert 1.0 <= result["ovl"] <= 5.0


@pytest.mark.slow
def test_pesq_score_wideband_in_range() -> None:
    clean, est = _audio_pair()
    result = _run_shim("pesq", clean, est, 16_000)
    assert 1.0 <= result["pesq"] <= 5.0


@pytest.mark.slow
def test_pesq_score_narrowband_at_8k() -> None:
    clean, est = _audio_pair()
    result = _run_shim("pesq", clean[::2], est[::2], 8_000)
    assert 1.0 <= result["pesq"] <= 5.0


@pytest.mark.slow
def test_pesq_rewards_clean_over_noisy() -> None:
    rng = _rng()
    clean = rng.standard_normal(SAMPLES_16K) * 0.1
    noise = rng.standard_normal(SAMPLES_16K) * 0.01
    clean_score = _run_shim("pesq", clean, clean, 16_000)["pesq"]
    noisy_score = _run_shim("pesq", clean, clean + noise, 16_000)["pesq"]
    assert clean_score > noisy_score


def test_available_metrics_in_metrics_venv() -> None:
    result = _run_shim("available", None, None, None)
    available = set(result["available"])
    assert "si_sdr" in available
    assert "dnsmos" in available  # onnxruntime is installed in the shared research venv
    assert available <= {"si_sdr", "dnsmos", "pesq"}
