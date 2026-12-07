# Purpose: Public entry point for the df.adapters package — re-exports the
#   ModelAdapter protocol so consumers import from df.adapters directly.
# Data & Logic Flow: Re-exports ModelInfo and ModelAdapter from base.py; no
#   processing logic lives here, keeping the package a thin contract surface.
# Key Components: ModelAdapter, ModelInfo (re-exported from base).

from .base import ModelAdapter, ModelInfo

__all__ = ["ModelAdapter", "ModelInfo"]
