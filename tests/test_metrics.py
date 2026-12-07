"""Tests for ``df.eval.metrics``: si_sdr and optional metric availability.

Covers the Task 14 contract: ``si_sdr(x, x)`` and ``si_sdr(x, 2*x)`` are
inf, ``si_sdr(clean, clean + 0.01*noise)`` exceeds 20 dB on the fixture
pair, ``available_metrics()`` always contains ``si_sdr``, and the optional
PESQ/STOI/DNSMOS helpers raise ``MetricUnavailable`` in this venv (pesq,
pystoi, onnxruntime are not installed by design).
"""

from __future__ import annotations

import numpy as np
import pytest

from df.eval.metrics import (
    MetricUnavailable,
    available_metrics,
    dnsmos_score,
    pesq_score,
    si_sdr,
    stoi_score,
)

SEED = 20261207
SIGNAL_LEN = 16_000


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def test_si_sdr_identical_signals_is_inf() -> None:
    x = _rng().standard_normal(SIGNAL_LEN)
    assert si_sdr(x, x) == float("inf")


def test_si_sdr_is_scale_invariant() -> None:
    x = _rng().standard_normal(SIGNAL_LEN)
    assert si_sdr(x, 2.0 * x) == float("inf")


def test_si_sdr_near_clean_signal_exceeds_20_db() -> None:
    rng = _rng()
    clean = rng.standard_normal(SIGNAL_LEN)
    noise = rng.standard_normal(SIGNAL_LEN)
    assert si_sdr(clean, clean + 0.01 * noise) > 20.0


def test_available_metrics_always_includes_si_sdr() -> None:
    assert "si_sdr" in available_metrics()


def test_pesq_score_raises_metric_unavailable() -> None:
    clean = np.zeros(SIGNAL_LEN)
    est = np.zeros(SIGNAL_LEN)
    with pytest.raises(MetricUnavailable):
        pesq_score(clean, est)


def test_stoi_score_raises_metric_unavailable() -> None:
    clean = np.zeros(SIGNAL_LEN)
    est = np.zeros(SIGNAL_LEN)
    with pytest.raises(MetricUnavailable):
        stoi_score(clean, est)


def test_dnsmos_score_raises_metric_unavailable() -> None:
    clean = np.zeros(SIGNAL_LEN)
    est = np.zeros(SIGNAL_LEN)
    with pytest.raises(MetricUnavailable):
        dnsmos_score(clean, est)
