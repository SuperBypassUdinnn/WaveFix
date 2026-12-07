"""Tests for the ModelAdapter protocol in df.adapters.base."""

import numpy as np
import pytest

from df.adapters.base import ModelAdapter, ModelInfo


class FakeAdapter(ModelAdapter):
    def __init__(self) -> None:
        self.info = ModelInfo("fake", "enhance", 48000, "in_process", ("cpu",), "MIT", "0")
        self.device: str | None = None

    def load(self, device: str) -> None:
        self.device = device

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        return chunk


def test_load_stores_device() -> None:
    adapter = FakeAdapter()
    adapter.load("cpu")
    assert adapter.device == "cpu"


def test_process_chunk_echoes_array() -> None:
    adapter = FakeAdapter()
    chunk = np.array([0.0, 1.0, -1.0])
    assert np.array_equal(adapter.process_chunk(chunk), chunk)


def test_close_is_noop() -> None:
    adapter = FakeAdapter()
    adapter.close()  # default no-op must not raise


def test_abstract_methods_enforced() -> None:
    class Incomplete(ModelAdapter):
        def __init__(self) -> None:
            self.info = ModelInfo(
                "incomplete", "enhance", 48000, "in_process", ("cpu",), "MIT", "0"
            )
            self.device: str | None = None

        def load(self, device: str) -> None:
            self.device = device

    with pytest.raises(TypeError):
        Incomplete()
