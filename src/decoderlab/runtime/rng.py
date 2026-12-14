"""Rank-local RNG snapshots; no device initialization for CPU execution."""

from __future__ import annotations

import random
import warnings
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist


def capture_rng(device="cpu") -> dict[str, Any]:
    numpy = np.random.get_state()
    snapshot = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": [numpy[0], numpy[1].tolist(), numpy[2], numpy[3], numpy[4]],
        "cuda": None,
    }
    if str(device).startswith("cuda"):
        snapshot["cuda"] = torch.cuda.get_rng_state(torch.device(device))
    return snapshot


def gather_rng(device="cpu"):
    local = capture_rng(device)
    if not (dist.is_available() and dist.is_initialized()):
        return [local]
    snapshots: list[dict[str, Any] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(snapshots, local)
    return cast(list[dict[str, Any]], snapshots)


def restore_rank_rng(snapshots, rank, world_size, device="cpu"):
    if len(snapshots) != world_size or not 0 <= rank < world_size:
        raise ValueError("RNG checkpoint world size/rank mismatch")
    snapshot = snapshots[rank]
    torch.set_rng_state(snapshot["torch"].cpu())
    random.setstate(snapshot["python"])
    numpy = snapshot["numpy"]
    np.random.set_state(
        (numpy[0], np.asarray(numpy[1], dtype=np.uint32), numpy[2], numpy[3], numpy[4])
    )
    if str(device).startswith("cuda"):
        if snapshot["cuda"] is None:
            raise ValueError("Checkpoint has no rank-local CUDA RNG state")
        torch.cuda.set_rng_state(snapshot["cuda"].cpu(), torch.device(device))


def warn_legacy_rng():
    warnings.warn(
        "Legacy checkpoint lacks rank-specific RNG state; exact distributed RNG continuation is unavailable",
        RuntimeWarning,
        stacklevel=2,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
