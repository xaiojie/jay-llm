"""Training device selection with explicit availability errors."""

import torch


def select_device(requested: str = "auto") -> torch.device:
    """Select CUDA, MPS, or CPU without hiding an explicit unavailable request."""

    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda device is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested mps device is unavailable")
    if requested not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"unknown device: {requested}")
    return torch.device(requested)
