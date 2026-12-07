"""Regression tests for the DeepFilterNet3 adapter (df.adapters.dfn3).

These tests are model-dependent: they require the DeepFilterNet3 weights to be
present in the local model cache (~/.cache/WaveFix/DeepFilterNet3 or
~/.cache/DeepFilterNet/DeepFilterNet3). They never trigger a model download.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from df.adapters.base import ModelInfo
from df.adapters.dfn3 import DFN3Adapter
from df.enhance import enhance, init_df
from df.io import load_audio


def _dfn3_weights_available() -> bool:
    return any(
        Path(path).expanduser().is_dir()
        for path in (
            "~/.cache/WaveFix/DeepFilterNet3",
            "~/.cache/DeepFilterNet/DeepFilterNet3",
        )
    )


requires_weights = pytest.mark.skipif(
    not _dfn3_weights_available(),
    reason=(
        "DeepFilterNet3 weights not cached in "
        "~/.cache/WaveFix/DeepFilterNet3 or ~/.cache/DeepFilterNet/DeepFilterNet3"
    ),
)


@requires_weights
def test_single_chunk_matches_direct_enhance() -> None:
    audio, _ = load_audio("assets/noisy_snr0.wav", sr=48000)  # df.io
    adapter = DFN3Adapter()
    adapter.load("cpu")
    out = adapter.process_chunk(audio.numpy())
    model, df_state, _, _ = init_df(log_level="ERROR", log_file=None)
    expected = enhance(model, df_state, audio, pad=True).cpu().numpy()
    np.testing.assert_array_equal(out, expected)


@requires_weights
def test_chunked_processing_shapes() -> None:
    audio, _ = load_audio("assets/noisy_snr0.wav", sr=48000)  # df.io
    adapter = DFN3Adapter()
    adapter.load("cpu")
    chunks = np.array_split(audio.numpy(), 3, axis=1)
    outputs = [adapter.process_chunk(chunk) for chunk in chunks]
    enhanced = np.concatenate(outputs, axis=1)
    assert enhanced.shape == audio.numpy().shape
    assert enhanced.shape[1] == audio.shape[1]
    assert enhanced.dtype == np.float32
    for output in outputs:
        assert output.dtype == np.float32


def test_info_fields() -> None:
    adapter = DFN3Adapter()
    expected = ModelInfo(
        "DeepFilterNet3",
        "enhance",
        48000,
        "in_process",
        ("cpu", "cuda"),
        "MIT",
        "0.5.7",
    )
    assert adapter.info == expected
    assert adapter.info.name == "DeepFilterNet3"
    assert adapter.info.task == "enhance"
    assert adapter.info.sample_rate == 48000
    assert adapter.info.isolation == "in_process"
    assert adapter.info.device_support == ("cpu", "cuda")
    assert adapter.info.license == "MIT"
    assert adapter.info.version == "0.5.7"
