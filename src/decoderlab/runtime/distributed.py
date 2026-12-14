"""Distributed Data Parallel utilities.

This module contains the low-level distributed-training helpers used
by DecoderLab.

The rest of the training code should not need to know about:
    - process-group initialization
    - ranks
    - world size
    - local rank
    - distributed barriers
    - distributed cleanup

Single-process execution remains fully supported. When the training
command is launched normally with:

    python -m decoderlab.cli.train --config configs/default.yaml

the distributed world size is treated as 1 and no process group is
created.

When launched with torchrun:

    torchrun --standalone --nproc_per_node=4 \
        -m decoderlab.cli.train \
        --config configs/default.yaml

this module initializes the process group and exposes the distributed
runtime information.

For local CPU-only DDP testing, set:

    DECODERLAB_DDP_CPU=1

and launch with:

    torchrun --standalone --nproc_per_node=2 \
        -m decoderlab.cli.train \
        --config configs/default.yaml
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

# ============================================================
# Distributed state
# ============================================================


@dataclass(frozen=True)
class DistributedContext:
    """Runtime information about the distributed process."""

    enabled: bool
    rank: int
    local_rank: int
    world_size: int

    @property
    def is_main_process(self) -> bool:
        """Return True for global rank zero."""

        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        """Return whether multiple processes are participating."""

        return self.world_size > 1


# ============================================================
# Environment helpers
# ============================================================


def _env_int(
    name: str,
    default: int,
) -> int:
    """Read an integer environment variable."""

    value = os.environ.get(name)

    if value is None:
        return default

    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name!r} must contain an integer, got {value!r}."
        ) from exc


def is_torchrun_environment() -> bool:
    """Return True when launched through torchrun.

    torchrun provides RANK, LOCAL_RANK, and WORLD_SIZE.
    """

    return (
        "RANK" in os.environ
        and "LOCAL_RANK" in os.environ
        and "WORLD_SIZE" in os.environ
    )


def is_cpu_ddp() -> bool:
    """Return True when CPU DDP testing has been explicitly requested."""

    return os.environ.get("DECODERLAB_DDP_CPU") == "1"


# ============================================================
# Initialization
# ============================================================


def initialize_ddp(
    *,
    backend: str | None = None,
) -> DistributedContext:
    """Initialize distributed training if required.

    Normal single-process execution does not create a process group.

    When torchrun environment variables are present, initialize the
    process group using the requested backend.

    For CUDA training, ``nccl`` is the preferred backend.

    When ``DECODERLAB_DDP_CPU=1`` is set, Gloo is used so that multiple
    DDP processes can be tested on a CPU-only training path even when
    CUDA is installed on the machine.

    Returns:
        DistributedContext describing the current process.
    """

    # --------------------------------------------------------
    # Already initialized
    # --------------------------------------------------------

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        local_rank = _env_int(
            "LOCAL_RANK",
            rank,
        )

        return DistributedContext(
            enabled=True,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )

    # --------------------------------------------------------
    # Normal single-process execution
    # --------------------------------------------------------

    if not is_torchrun_environment():
        return DistributedContext(
            enabled=False,
            rank=0,
            local_rank=0,
            world_size=1,
        )

    # --------------------------------------------------------
    # Read torchrun environment
    # --------------------------------------------------------

    rank = _env_int(
        "RANK",
        0,
    )

    local_rank = _env_int(
        "LOCAL_RANK",
        0,
    )

    world_size = _env_int(
        "WORLD_SIZE",
        1,
    )

    if world_size < 1:
        raise ValueError("WORLD_SIZE must be at least 1.")

    if rank < 0 or rank >= world_size:
        raise ValueError(
            f"Invalid distributed rank: rank={rank}, world_size={world_size}."
        )

    if local_rank < 0:
        raise ValueError(f"LOCAL_RANK must be non-negative, got {local_rank}.")

    # --------------------------------------------------------
    # Select backend
    # --------------------------------------------------------

    if backend is None:
        if is_cpu_ddp():
            backend = "gloo"
        elif torch.cuda.is_available():
            backend = "nccl"
        else:
            backend = "gloo"

    # --------------------------------------------------------
    # Validate backend
    # --------------------------------------------------------

    if backend == "nccl" and not torch.cuda.is_available():
        raise RuntimeError(
            "Distributed backend 'nccl' was requested, but CUDA is not available."
        )

    # --------------------------------------------------------
    # Select CUDA device before NCCL initialization
    # --------------------------------------------------------

    if backend == "nccl":
        set_device_for_process()

    # --------------------------------------------------------
    # Initialize process group
    # --------------------------------------------------------

    init_kwargs = {"backend": backend, "rank": rank, "world_size": world_size}
    if backend == "nccl":
        # Bind the communicator as well as the current CUDA context to this rank.
        init_kwargs["device_id"] = torch.device("cuda", local_rank)
    dist.init_process_group(**init_kwargs)

    return DistributedContext(
        enabled=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )


# ============================================================
# Accessors
# ============================================================


def is_distributed() -> bool:
    """Return True when a distributed process group is active."""

    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Return the global process rank."""

    if not is_distributed():
        return 0

    return dist.get_rank()


def get_local_rank() -> int:
    """Return the local GPU/process rank.

    Outside torchrun this is always zero.
    """

    return _env_int(
        "LOCAL_RANK",
        0,
    )


def get_world_size() -> int:
    """Return the number of participating processes."""

    if not is_distributed():
        return 1

    return dist.get_world_size()


def is_main_process() -> bool:
    """Return True only on global rank zero."""

    return get_rank() == 0


# ============================================================
# Device helpers
# ============================================================


def get_local_device() -> str:
    """Return the device assigned to this process.

    In distributed CUDA execution each process receives one GPU
    through LOCAL_RANK.

    In CPU DDP testing, every process uses ``cpu``.

    In normal single-process execution this returns ``cuda`` when
    CUDA is available and ``cpu`` otherwise.
    """

    if is_cpu_ddp():
        return "cpu"

    if torch.cuda.is_available():
        if is_torchrun_environment():
            local_rank = get_local_rank()

            if local_rank >= torch.cuda.device_count():
                raise RuntimeError(
                    "LOCAL_RANK is larger than the number of "
                    "available CUDA devices: "
                    f"local_rank={local_rank}, "
                    f"device_count={torch.cuda.device_count()}."
                )

            return f"cuda:{local_rank}"

        return "cuda"

    return "cpu"


def set_device_for_process() -> str:
    """Set and return the CUDA device for the current process.

    This is only relevant for CUDA execution.

    In CPU DDP mode this simply returns ``cpu``.

    Returns:
        Device string such as ``cuda:0`` or ``cpu``.
    """

    device = get_local_device()

    if device.startswith("cuda:"):
        local_rank = int(device.split(":", 1)[1])

        torch.cuda.set_device(local_rank)

    return device


# ============================================================
# Synchronization
# ============================================================


def barrier() -> None:
    """Synchronize all distributed processes.

    No-op for normal single-process execution.
    """

    if not is_distributed():
        return

    if dist.get_backend() == "nccl":
        # Also cover process groups initialized by an external launcher/caller.
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


# ============================================================
# Cleanup
# ============================================================


def destroy_ddp() -> None:
    """Destroy the distributed process group.

    Safe to call during normal single-process execution.
    """

    if not is_distributed():
        return

    dist.destroy_process_group()


# ============================================================
# Validation
# ============================================================


def validate_world_size(
    *,
    expected: int | None = None,
) -> None:
    """Validate the current distributed world size.

    Args:
        expected:
            If supplied, require exactly this world size.
    """

    world_size = get_world_size()

    if expected is not None and world_size != expected:
        raise RuntimeError(
            f"Unexpected distributed world size: expected {expected}, got {world_size}."
        )


def validate_cuda_rank() -> None:
    """Validate the local CUDA rank against available devices."""

    # CPU DDP deliberately does not use CUDA ranks.
    if is_cpu_ddp():
        return

    # CPU-only systems do not have CUDA ranks to validate.
    if not torch.cuda.is_available():
        return

    local_rank = get_local_rank()
    device_count = torch.cuda.device_count()

    if local_rank >= device_count:
        raise RuntimeError(
            "Invalid LOCAL_RANK for available CUDA devices: "
            f"local_rank={local_rank}, "
            f"device_count={device_count}."
        )


# ============================================================
# Reduction helpers
# ============================================================


def all_reduce_sum(
    value: torch.Tensor,
) -> torch.Tensor:
    """Return the sum of ``value`` across all processes.

    The input tensor is not modified.

    For single-process execution this simply returns a clone.
    """

    result = value.clone()

    if is_distributed():
        dist.all_reduce(
            result,
            op=dist.ReduceOp.SUM,
        )

    return result


def all_reduce_mean(
    value: torch.Tensor,
) -> torch.Tensor:
    """Return the mean of ``value`` across all processes.

    The input tensor is not modified.

    For single-process execution this simply returns a clone.
    """

    result = value.clone()

    if is_distributed():
        dist.all_reduce(
            result,
            op=dist.ReduceOp.SUM,
        )

        result /= get_world_size()

    return result


# ============================================================
# Context creation
# ============================================================


def create_distributed_context(
    *,
    backend: str | None = None,
) -> DistributedContext:
    """Initialize DDP and return its runtime context.

    This is the main entry point intended for the CLI/training
    orchestration layer.
    """

    context = initialize_ddp(
        backend=backend,
    )

    # CPU/single-process setup must not validate an unused CUDA context.
    if context.enabled and dist.get_backend() == "nccl":
        validate_cuda_rank()

    return context


# ============================================================
# Model wrapping
# ============================================================


def wrap_model(
    model: torch.nn.Module,
    distributed: DistributedContext,
) -> torch.nn.Module:
    """Wrap the model with DistributedDataParallel when required."""

    if not distributed.is_distributed:
        return model

    from torch.nn.parallel import DistributedDataParallel

    if next(model.parameters()).device.type == "cuda":
        return DistributedDataParallel(
            model,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
        )

    return DistributedDataParallel(model)
