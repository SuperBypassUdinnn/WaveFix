"""Device resolution tests for ``df.device.resolve_device``.

All torch CUDA probing is monkeypatched, so the suite runs green on any host,
with or without a real GPU.
"""

import pytest
import torch

from df.device import resolve_device


def _cuda_available(monkeypatch, value: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: value)


def _cuda_allocation_ok(monkeypatch) -> None:
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, device=None: self)


def _cuda_allocation_fail(monkeypatch) -> None:
    def boom(self, device=None):
        raise RuntimeError("no CUDA devices")

    monkeypatch.setattr(torch.Tensor, "cuda", boom)


def test_auto_returns_cuda_when_available(monkeypatch):
    _cuda_available(monkeypatch, True)
    _cuda_allocation_ok(monkeypatch)
    device = resolve_device("auto")
    assert device.type == "cuda"
    assert device.index == 0


def test_auto_returns_cpu_when_cuda_unavailable(monkeypatch):
    _cuda_available(monkeypatch, False)
    assert resolve_device("auto") == torch.device("cpu")


def test_auto_returns_cpu_when_allocation_fails(monkeypatch):
    _cuda_available(monkeypatch, True)
    _cuda_allocation_fail(monkeypatch)
    assert resolve_device("auto") == torch.device("cpu")


def test_cpu_passthrough():
    assert resolve_device("cpu") == torch.device("cpu")


def test_cuda_passthrough():
    assert resolve_device("cuda") == torch.device("cuda")


def test_cuda_index_passthrough():
    assert resolve_device("cuda:0") == torch.device("cuda:0")


def test_cuda_out_of_range_raises_value_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError):
        resolve_device("cuda:9")


def test_invalid_device_type_raises_value_error():
    with pytest.raises(ValueError):
        resolve_device("tpu")
