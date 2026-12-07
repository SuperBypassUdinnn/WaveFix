# Purpose: Resolve a user-facing device specification ("auto", "cpu", "cuda",
# "cuda:N") into a torch.device for the WaveFix CLI inference path.
# Data & Logic Flow: spec string -> branch on value -> "auto" probes
#   torch.cuda.is_available() and attempts a 1-element tensor allocation on
#   cuda:0 (falling back to cpu on any failure); "cpu" passes through;
#   "cuda"/"cuda:N" are validated via torch.device() plus a CUDA index range
#   check, with invalid specs raising ValueError -> torch.device output.
# Key Components: resolve_device(spec="auto") -> torch.device.

import torch


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve a device specification to a ``torch.device``.

    "auto" selects CUDA when ``torch.cuda.is_available()`` and a 1-element
    tensor allocates on ``cuda:0`` without raising, otherwise CPU. "cpu"
    passes through. "cuda" and "cuda:N" are validated via ``torch.device()``;
    an invalid device type or a CUDA index out of range raises ValueError.
    """
    if spec == "auto":
        if torch.cuda.is_available():
            try:
                torch.tensor([1.0]).cuda(0)
            except Exception:
                return torch.device("cpu")
            return torch.device("cuda:0")
        return torch.device("cpu")

    if spec == "cpu":
        return torch.device("cpu")

    try:
        device = torch.device(spec)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc

    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(
                "no CUDA device %d (only %d device(s) available)"
                % (index, torch.cuda.device_count())
            )
    return device
