"""Shared precision policy; auto preserves CUDA FP16 / CPU FP32 behavior."""

import torch

PRECISIONS = ("auto", "fp32", "fp16", "bf16")


def get_amp_dtype(device: str, bf16: bool = False, *, precision: str = "auto"):
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision: {precision!r}")
    if precision == "fp32":
        return None
    if not device.startswith("cuda"):
        if precision != "auto":
            raise ValueError(f"{precision} precision requires a CUDA device")
        return None
    if precision == "bf16" or (precision == "auto" and bf16):
        if not torch.cuda.is_bf16_supported():
            if precision == "bf16":
                raise ValueError("bf16 precision is not supported by this CUDA device")
        else:
            return torch.bfloat16
    return torch.float16
