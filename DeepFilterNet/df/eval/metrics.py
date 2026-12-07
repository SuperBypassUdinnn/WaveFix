"""Scale-invariant SDR and optional speech-quality metrics.

Purpose:
  Provide the metric primitives consumed by the Task 15 bench harness: a
  dependency-free ``si_sdr`` (scale-invariant signal-to-distortion ratio in
  dB) plus thin optional wrappers for PESQ, STOI and DNSMOS that degrade
  gracefully by raising ``MetricUnavailable`` when their third-party
  dependencies (pesq, pystoi, onnxruntime) are missing.

Data & Logic Flow:
  si_sdr(ref, est) -> float: reshape both inputs to 1-D float64, solve the
  optimal scale alpha = <ref, est> / <ref, ref>, split the estimate into
  the scaled target (alpha * ref) and the residual noise, and return
  10 * log10(target_power / noise_power). A zero residual (identical or
  purely scaled signals) yields float("inf").
  pesq_score / stoi_score / dnsmos_score: lazily import their optional
  dependency and raise MetricUnavailable("pip install pesq pystoi /
  onnxruntime") on ImportError.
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


def pesq_score(ref: np.ndarray, est: np.ndarray, sr: int = 16_000) -> float:
    """PESQ score; requires ``pip install pesq``."""
    try:
        import pesq  # noqa: F401
    except ImportError as exc:
        raise MetricUnavailable("pip install pesq pystoi / onnxruntime") from exc
    raise NotImplementedError("pesq is installed but pesq_score is not wired yet")


def stoi_score(ref: np.ndarray, est: np.ndarray, sr: int = 16_000) -> float:
    """STOI score; requires ``pip install pystoi``."""
    try:
        import stoi  # noqa: F401
    except ImportError as exc:
        raise MetricUnavailable("pip install pesq pystoi / onnxruntime") from exc
    raise NotImplementedError("pystoi is installed but stoi_score is not wired yet")


def dnsmos_score(ref: np.ndarray, est: np.ndarray, sr: int = 16_000) -> float:
    """DNSMOS score; requires ``pip install onnxruntime``."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError as exc:
        raise MetricUnavailable("pip install pesq pystoi / onnxruntime") from exc
    raise NotImplementedError("onnxruntime is installed but dnsmos_score is not wired yet")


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
