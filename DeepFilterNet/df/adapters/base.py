# Purpose: Define the ModelAdapter protocol — the single model contract every
#   model (DeepFilterNet3 today, third-party later) is consumed through by the
#   CLI, the GUI, the registry, and the benchmark harness.
# Data & Logic Flow: ModelInfo carries static model metadata
#   (name, task, sample_rate, isolation, device_support, license, version);
#   ModelAdapter exposes load(device) plus streaming process_chunk(chunk) that
#   returns one array or a stem-name-to-array mapping, and a default no-op
#   close(); concrete adapters subclass it and implement the abstract methods.
# Key Components: ModelInfo (frozen dataclass), ModelAdapter (abstract base
#   class with abstract load/process_chunk and a concrete no-op close).

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelInfo:
    name: str
    task: str  # "enhance" | "restore" | "separate"
    sample_rate: int
    isolation: str  # "in_process" | "subprocess"
    device_support: tuple[str, ...]  # subset of ("cpu", "cuda")
    license: str
    version: str


class ModelAdapter(ABC):
    """Abstract contract every model adapter must implement."""

    info: ModelInfo

    @abstractmethod
    def load(self, device: str) -> None: ...

    @abstractmethod
    def process_chunk(self, chunk: np.ndarray) -> np.ndarray | dict[str, np.ndarray]: ...

    def close(self) -> None:
        """Release adapter resources. Default implementation is a no-op."""
