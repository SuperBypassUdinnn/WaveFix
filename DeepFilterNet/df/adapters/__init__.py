# Purpose: Public entry point for the df.adapters package — re-exports the
#   ModelAdapter protocol and the bundled model adapters so consumers import
#   from df.adapters directly.
# Data & Logic Flow: Re-exports ModelInfo and ModelAdapter from base.py plus
#   DFN3Adapter from dfn3.py; no processing logic lives here, keeping the
#   package a thin contract surface.
# Key Components: ModelAdapter, ModelInfo (re-exported from base), DFN3Adapter
#   (re-exported from dfn3).

from .base import ModelAdapter, ModelInfo
from .dfn3 import DFN3Adapter

__all__ = ["ModelAdapter", "ModelInfo", "DFN3Adapter"]
