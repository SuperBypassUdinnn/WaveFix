# Purpose: DeepFilterNet3 (v0.5.7) concrete ModelAdapter — loads the bundled
#   DeepFilterNet3 checkpoint through df.enhance.init_df and exposes the
#   enhancement pipeline through the Task 5 ModelAdapter protocol
#   (load / process_chunk / close).
# Data & Logic Flow: load(device) runs init_df(log_level="ERROR") to obtain the
#   model and DF state, pins sample_rate from df_state.sr(), and moves the model
#   to the requested torch device; process_chunk(chunk) converts a float32
#   [C, T] numpy chunk to a tensor, enhances it with df.enhance.enhance(..., pad=True),
#   keeping the model on the device enhance() targets internally (get_device())
#   so feature and model devices always match, and returns a float32 numpy
#   array of the same shape; close() drops the model and DF references.
# Key Components: DFN3Adapter (ModelAdapter subclass), info (ModelInfo constant
#   pinning name, task, sample rate, isolation, device support, license, version).

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from df.adapters.base import ModelAdapter, ModelInfo
from df.enhance import enhance, init_df
from df.modules import get_device
from libdf import DF


class DFN3Adapter(ModelAdapter):
    """DeepFilterNet3 enhancement adapter (v0.5.7)."""

    info = ModelInfo(
        "DeepFilterNet3",
        "enhance",
        48000,
        "in_process",
        ("cpu", "cuda"),
        "MIT",
        "0.5.7",
    )

    def __init__(self) -> None:
        self.model: Optional[torch.nn.Module] = None
        self.df_state: Optional[DF] = None
        self.device: torch.device = torch.device("cpu")
        self.sample_rate: int = 0

    def load(self, device: str) -> None:
        self.model, self.df_state, _, _ = init_df(log_level="ERROR", log_file=None)
        self.device = torch.device(device)
        self.sample_rate = int(self.df_state.sr())
        self.model.to(self.device)

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        if self.model is None or self.df_state is None:
            raise RuntimeError("DFN3Adapter is not loaded; call load(device) first")
        audio = torch.from_numpy(chunk)
        # enhance() places STFT features on get_device(); keep the model on that
        # device so inference targets match the feature device. CPU-only hosts
        # run entirely on CPU; CUDA hosts run on CUDA regardless of load(device).
        self.model.to(get_device())
        enhanced = enhance(self.model, self.df_state, audio, pad=True)
        return enhanced.cpu().numpy()

    def close(self) -> None:
        self.model = None
        self.df_state = None
        self.sample_rate = 0
