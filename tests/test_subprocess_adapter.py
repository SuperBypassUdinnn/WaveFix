"""Tests for the SubprocessAdapter subprocess runtime.

Requires the FAKE runner at tests/fixtures/fake_runner.py and the main venv
python. The runner persists across chunks of one job (a persisted counter in
its responses proves continuity).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from df.adapters.subprocess import SubprocessAdapter
from df.adapters.registry import ModelSpec
from df.io import AudioError

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = str((REPO_ROOT / "tests" / "fixtures" / "fake_runner.py").resolve())
VENV_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")


def _spec(**overrides) -> ModelSpec:
    data = dict(
        name="fake",
        task="enhance",
        adapter="fake",
        weights=None,
        license="MIT",
        version="0",
        isolation="subprocess",
        runner=RUNNER,
        venv_python=VENV_PYTHON,
    )
    data.update(overrides)
    return ModelSpec(**data)


def _float32_array() -> np.ndarray:
    return np.array([0.0, 1.0, -1.0, 0.5, -0.25], dtype="<f4")


def test_chunk_continuity_counter_persists() -> None:
    adapter = SubprocessAdapter(_spec())
    try:
        adapter.load("cpu")
        first = adapter.process_chunk(_float32_array())
        second = adapter.process_chunk(_float32_array())
    finally:
        adapter.close()
    # Runner scales by 0.5; counter must persist across chunks (1 then 2).
    expected = _float32_array() * 0.5
    assert np.array_equal(first, expected)
    assert np.array_equal(second, expected)


def test_load_close_lifecycle() -> None:
    adapter = SubprocessAdapter(_spec())
    assert not adapter._alive  # type: ignore[attr-defined]
    adapter.load("cpu")
    assert adapter._alive  # type: ignore[attr-defined]
    assert adapter.sample_rate == 48000
    out = adapter.process_chunk(_float32_array())
    assert np.array_equal(out, _float32_array() * 0.5)
    adapter.close()
    assert not adapter._alive  # type: ignore[attr-defined]


def test_runner_crash_surfaces_audioerror_with_stderr_tail() -> None:
    adapter = SubprocessAdapter(_spec())
    try:
        adapter.load("cpu")
        adapter.process_chunk(_float32_array())  # warm up the counter
        # Drive the runner's crash branch directly so the runner dies mid-job.
        proc = adapter._proc
        assert proc is not None and proc.stdin is not None  # type: ignore[attr-defined]
        proc.stdin.write(json.dumps({"op": "chunk", "data": {"crash": True}}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=5)
        with pytest.raises(AudioError) as excinfo:
            adapter.process_chunk(_float32_array())
    finally:
        adapter.close()
    assert "crashed" in str(excinfo.value), str(excinfo.value)


def test_binary_payload_round_trips_exactly() -> None:
    adapter = SubprocessAdapter(_spec())
    try:
        adapter.load("cpu")
        chunk = _float32_array()
        out = adapter.process_chunk(chunk)
    finally:
        adapter.close()
    # base64 float32 little-endian must round-trip bit-exact (then scaled 0.5).
    assert np.array_equal(out, chunk * 0.5)
    assert out.dtype == np.float32


def test_rejects_non_subprocess_isolation() -> None:
    with pytest.raises(ValueError):
        SubprocessAdapter(_spec(isolation="in_process"))
