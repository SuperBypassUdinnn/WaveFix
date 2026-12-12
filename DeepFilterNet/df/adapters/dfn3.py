# Purpose: DeepFilterNet3 (v0.5.7) concrete ModelAdapter — loads the bundled
#   DeepFilterNet3 checkpoint through df.enhance.init_df and exposes the
#   enhancement pipeline through the Task 5 ModelAdapter protocol
#   (load / process_chunk / close).
# Data & Logic Flow: load(device) runs init_df(model_base_dir=self.weights_dir)
#   when the spec's weights resolve to a model directory (e.g. DeepFilterNet2,
#   whose own config.ini/checkpoints drive ModelParams through init_df); when
#   weights_dir is None the bundled-default DeepFilterNet3 is loaded. It then
#   pins sample_rate from df_state.sr(), and moves the model to the requested
#   torch device; process_chunk(chunk) converts a float32
#   [C, T] numpy chunk to a tensor, enhances it with df.enhance.enhance(..., pad=True),
#   computing strictly on the device pinned at load() (the model is never
#   re-targeted at get_device(), so an explicit load("cpu") is honored even
#   when config resolves CUDA), and returns a float32 numpy array of the same
#   shape; close() drops the model and DF references.
# Key Components: DFN3Adapter (ModelAdapter subclass), info (ModelInfo constant
#   pinning name, task, sample rate, isolation, device support, license, version).

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from df.adapters.base import ModelAdapter, ModelInfo
from df.config import config
from df.enhance import enhance, init_df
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

    def __init__(
        self,
        post_filter: bool = False,
        atten_lim_db: Optional[float] = None,
        weights_dir: Optional[str] = None,
    ) -> None:
        self.post_filter = post_filter
        self.atten_lim_db = atten_lim_db
        # Resolved model directory (ensure_weights result) or None, which keeps
        # the bundled-default DeepFilterNet3 behavior.
        self.weights_dir = weights_dir
        self.model: Optional[torch.nn.Module] = None
        self.df_state: Optional[DF] = None
        self.device: torch.device = torch.device("cpu")
        self.sample_rate: int = 0

    def load(self, device: str) -> None:
        self.model, self.df_state, _, _ = init_df(
            model_base_dir=self.weights_dir,
            post_filter=self.post_filter,
            log_level="ERROR",
            log_file=None,
        )
        self.device = torch.device(device)
        self.sample_rate = int(self.df_state.sr())
        # df.enhance.enhance() routes its feature tensors through get_device(),
        # which reads the train-section DEVICE config; pin it to the loaded
        # device so features and weights always agree (same mechanism the
        # legacy GUI backend used via apply_device).
        config.set("DEVICE", device, str, "train")
        self.model.to(self.device)

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        if self.model is None or self.df_state is None:
            raise RuntimeError("DFN3Adapter is not loaded; call load(device) first")
        # Compute strictly on the device pinned at load(); never re-target the
        # model at get_device(), which would override an explicit load(device)
        # (e.g. --device cpu) whenever config resolves CUDA.
        self.model.to(self.device)
        audio = torch.from_numpy(chunk)
        enhanced = enhance(
            self.model, self.df_state, audio, pad=True, atten_lim_db=self.atten_lim_db
        )
        return enhanced.cpu().numpy()

    def close(self) -> None:
        self.model = None
        self.df_state = None
        self.sample_rate = 0
