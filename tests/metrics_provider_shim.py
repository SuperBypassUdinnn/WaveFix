"""Subprocess shim running the ``df.eval.metrics`` providers in research/venvs/shared.

Usage:
    research/venvs/shared/bin/python tests/metrics_provider_shim.py available
    research/venvs/shared/bin/python tests/metrics_provider_shim.py dnsmos \
        <clean.wav> <est.wav> <sr>
    research/venvs/shared/bin/python tests/metrics_provider_shim.py pesq \
        <clean.wav> <est.wav> <sr>

Prints exactly one JSON object on stdout. Driven by tests/test_metric_providers.py
so the main venv stays dependency-free (onnxruntime, torch and pesq live only
in the isolated shared research venv created by research/setup_shared.sh).
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "DeepFilterNet") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "DeepFilterNet"))

import numpy as np  # noqa: E402
from df.eval.metrics import available_metrics, dnsmos_score, pesq_score  # noqa: E402


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wav:
        sample_width = wav.getsampwidth()
        channels = wav.getnchannels()
        sr = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if sample_width != 2:
        raise ValueError(f"shim supports only 16-bit PCM wav, got {sample_width}-byte samples")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr


def _emit(payload: object) -> None:
    print(json.dumps(payload))


def main(argv: list[str]) -> int:
    func = argv[1]
    if func == "available":
        if len(argv) != 2:
            raise SystemExit(f"usage: python {argv[0]} available")
        _emit({"available": available_metrics()})
        return 0
    if len(argv) != 5:
        raise SystemExit(f"usage: python {argv[0]} <dnsmos|pesq> <clean.wav> <est.wav> <sr>")
    _, func, clean_path, est_path, sr_str = argv
    clean, _clean_sr = _read_wav(clean_path)
    est, _est_sr = _read_wav(est_path)
    sr = int(sr_str)
    if func == "dnsmos":
        _emit({"ovl": dnsmos_score(clean, est, sr)})
    elif func == "pesq":
        _emit({"pesq": pesq_score(clean, est, sr)})
    else:
        raise SystemExit(f"unknown function: {func}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
