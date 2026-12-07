# Purpose: Public API surface for the ``df.eval`` metrics package — exposes the
#   speech/enhancement quality metrics (si_sdr, pesq, stoi, dnsmos) plus
#   capability discovery so callers can probe which backends are installed.
# Data & Logic Flow: each metric function consumes clean and enhanced audio
#   (or a mono reference) and returns a numeric score; ``available_metrics``
#   reports which metric backends are present without computing anything.
# Key Components: available_metrics, si_sdr, pesq_score, stoi_score,
#   dnsmos_score, MetricUnavailable.
"""Public API for the ``df.eval`` metrics package."""

from .metrics import (
    MetricUnavailable,
    available_metrics,
    dnsmos_score,
    pesq_score,
    si_sdr,
    stoi_score,
)

__all__ = [
    "MetricUnavailable",
    "available_metrics",
    "dnsmos_score",
    "pesq_score",
    "si_sdr",
    "stoi_score",
]
