"Runtime device."

from __future__ import annotations

import torch


def resolve_device(requested: str) -> str:
    if not isinstance(requested, str):
        raise ValueError("Device must be a string: auto, cuda or cpu.")

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")

    if requested not in {"cuda", "cpu"}:
        raise ValueError(f"Unknown device: {requested!r}. Expected auto | cuda | cpu.")

    return requested
