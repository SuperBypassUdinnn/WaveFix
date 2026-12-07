"""Scale-invariant SDR and optional speech-quality metrics.

Purpose:
  Provide the metric primitives consumed by the Task 15 bench harness: a
  dependency-free ``si_sdr`` (scale-invariant signal-to-distortion ratio in
  dB) plus thin optional wrappers for PESQ, STOI and DNSMOS that degrade
  gracefully by raising ``MetricUnavailable`` when their third-party
  dependencies (pesq, pystoi, onnxruntime) are missing. The optional
  dependencies live in the isolated ``research/venvs/metrics`` venv (see
  ``research/setup_metrics.sh``); the MAIN venv must never list them.

Data & Logic Flow:
  si_sdr(ref, est) -> float: reshape both inputs to 1-D float64, solve the
  optimal scale alpha = <ref, est> / <ref, ref>, split the estimate into
  the scaled target (alpha * ref) and the residual noise, and return
  10 * log10(target_power / noise_power). A zero residual (identical or
  purely scaled signals) yields float("inf").
  pesq_score(ref, est, sr) -> float: PESQ via the optional ``pesq`` package
  (narrowband at 8 kHz, wideband at 16 kHz; other rates are resampled to
  16 kHz inside the provider).
  dnsmos_score(ref_clean, est, sr) -> float: DNSMOS OVRL of the *estimated*
  signal (no-reference; ``ref_clean`` is accepted for signature symmetry and
  unused). Audio is resampled to 16 kHz inside the provider when needed and
  scored with the repo's ``DeepFilterNet/df/scripts/dnsmos_v2.py`` ONNX
  inference, which requires ``onnxruntime``; the ONNX model is downloaded
  once on first use to the appdirs cache.
  pesq_score / stoi_score / dnsmos_score lazily import their optional
  dependency and raise MetricUnavailable on ImportError.
  available_metrics() -> list[str]: always ["si_sdr"], extended with any of
  "pesq"/"stoi"/"dnsmos" whose module imports successfully in this env.

Key Components:
  - MetricUnavailable: error raised by optional metrics when a dep is missing.
  - si_sdr(ref, est): scale-invariant SDR in dB, dependency-free.
  - pesq_score / stoi_score / dnsmos_score: optional metric helpers.
  - available_metrics(): names of metrics usable in this environment.
"""

from __future__ import annotations

import numpy as np


class MetricUnavailable(ImportError):
    """Raised by an optional metric whose third-party dependency is missing."""

    def __init__(self, hint: str) -> None:
        super().__init__(f"metric unavailable: {hint}")
        self.hint = hint


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """Scale-invariant signal-to-distortion ratio between ``ref`` and ``est``.

    Returns the SI-SDR in dB computed with the optimal scaling of ``ref``.
    Returns float("inf") when ``est`` is an exact scaled copy of ``ref``
    (zero distortion residual).
    """
    reference = np.asarray(ref, dtype=np.float64).reshape(-1)
    estimate = np.asarray(est, dtype=np.float64).reshape(-1)
    eps = np.finfo(np.float64).eps

    ref_power = float(reference @ reference)
    alpha = float(reference @ estimate) / (ref_power + eps)
    target = alpha * reference
    noise = estimate - target

    noise_power = float(noise @ noise)
    if noise_power == 0.0:
        return float("inf")

    target_power = float(target @ target)
    return float(10.0 * np.log10((target_power + eps) / (noise_power + eps)))


def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Linear-interpolation resample of mono audio to 16 kHz (numpy only)."""
    if sr == 16_000:
        return np.asarray(audio, dtype=np.float64).reshape(-1).astype(np.float32, copy=False)
    if sr <= 0:
        raise ValueError(f"sample rate must be positive, got {sr}")
    source = np.asarray(audio, dtype=np.float64).reshape(-1)
    duration = len(source) / sr
    target_len = max(1, int(round(duration * 16_000)))
    x_src = np.linspace(0.0, 1.0, len(source), endpoint=False)
    x_dst = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(x_dst, x_src, source).astype(np.float32)


def pesq_score(ref: np.ndarray, est: np.ndarray, sr: int = 16_000) -> float:
    """PESQ of ``est`` against ``ref`` via the optional ``pesq`` package.

    Narrowband (8 kHz) and wideband (16 kHz) are used directly; any other
    rate is resampled to 16 kHz (wideband) inside the provider. Requires
    ``pip install pesq`` in the metrics venv.
    """
    try:
        import pesq  # noqa: F401
    except ImportError as exc:
        raise MetricUnavailable("pip install pesq") from exc
    reference = np.asarray(ref, dtype=np.float64).reshape(-1)
    estimate = np.asarray(est, dtype=np.float64).reshape(-1)
    if sr == 8_000:
        mode = "nb"
    else:
        mode = "wb"
        if sr != 16_000:
            reference = _resample_to_16k(reference, sr)
            estimate = _resample_to_16k(estimate, sr)
            sr = 16_000
    return float(pesq.pesq(sr, reference, estimate, mode))


def stoi_score(ref: np.ndarray, est: np.ndarray, sr: int = 16_000) -> float:
    """STOI score; requires ``pip install pystoi``."""
    try:
        import stoi  # noqa: F401
    except ImportError as exc:
        raise MetricUnavailable("pip install pystoi") from exc
    raise NotImplementedError("pystoi is installed but stoi_score is not wired yet")


def dnsmos_score(ref_clean: np.ndarray, est: np.ndarray, sr: int = 16_000) -> float:
    """DNSMOS OVRL of the *estimated* signal (no-reference metric).

    ``ref_clean`` is accepted for signature symmetry with the other providers
    and is intentionally unused: DNSMOS scores the estimate directly. Audio is
    resampled to 16 kHz inside the provider when ``sr`` differs, then scored
    with the repo's ``DeepFilterNet/df/scripts/dnsmos_v2.py`` ONNX inference,
    which requires ``onnxruntime``. The ONNX model is downloaded once on
    first use to the appdirs cache (~/.cache/WaveFix).
    """
    del ref_clean  # DNSMOS is no-reference; the estimate is scored directly.
    try:
        import onnxruntime  # noqa: F401  (dependency gate)
    except ImportError as exc:
        raise MetricUnavailable("pip install onnxruntime") from exc
    try:
        from df.scripts.dnsmos_v2 import INPUT_LENGTH, dnsmos_local, download_onnx_model
        from df.scripts.dnsmos import SR as DNSMOS_SR
    except ImportError as exc:
        raise MetricUnavailable("df.scripts.dnsmos_v2 unavailable in this environment") from exc

    audio = np.asarray(est, dtype=np.float64).reshape(-1)
    if sr != DNSMOS_SR:
        audio = _resample_to_16k(audio, sr)
    # dnsmos_local requires num_hops = floor(len / SR) - INPUT_LENGTH + 1 > 0,
    # i.e. at least 10 s of audio at 16 kHz; pad short signals accordingly.
    min_len = int(INPUT_LENGTH * DNSMOS_SR) + DNSMOS_SR
    if len(audio) < min_len:
        audio = np.pad(audio, (0, min_len - len(audio)), mode="wrap")
    onnx_path = download_onnx_model()
    _sig, _bak, ovrl = dnsmos_local(np.asarray(audio, dtype=np.float32), onnx_path)
    return float(ovrl)


def available_metrics() -> list[str]:
    """Names of metrics usable in this environment (always includes si_sdr)."""
    metrics: list[str] = ["si_sdr"]
    for name, module in (("pesq", "pesq"), ("stoi", "pystoi"), ("dnsmos", "onnxruntime")):
        try:
            __import__(module)
        except ImportError:
            continue
        metrics.append(name)
    return metrics
