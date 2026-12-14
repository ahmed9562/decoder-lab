"""Factories for creating training components."""

from __future__ import annotations

import math
from typing import cast

import torch

from decoderlab.runtime.distributed import (
    DistributedContext,
)

from ..config import (
    GPTConfig,
    TrainConfig,
)
from ..model import DecoderLab
from .lr_scheduler import (
    WarmupCosineScheduler,
)


def get_global_tokens_per_step(
    train_config: TrainConfig,
    gpt_config: GPTConfig,
    distributed: DistributedContext,
) -> int:
    return (
        train_config.batch_size
        * train_config.gradient_accumulation_steps
        * gpt_config.block_size
        * distributed.world_size
    )


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    train_config: TrainConfig,
    tokens_per_step: int,
    *,
    total_tokens: int | None = None,
    learning_rate: float | None = None,
    warmup_tokens: int | None = None,
    min_learning_rate: float | None = None,
) -> WarmupCosineScheduler:
    """Build a warmup + cosine LR scheduler."""

    scheduler_config = train_config.lr_scheduler

    if scheduler_config.type != "cosine":
        raise ValueError(f"Unsupported LR scheduler type: {scheduler_config.type}")

    if total_tokens is None:
        total_tokens = train_config.train_tokens

    if learning_rate is None:
        learning_rate = train_config.learning_rate

    if warmup_tokens is None:
        warmup_tokens = scheduler_config.warmup_tokens

    if min_learning_rate is None:
        min_learning_rate = scheduler_config.min_learning_rate

    if total_tokens <= 0:
        raise ValueError("total_tokens must be positive.")

    if tokens_per_step <= 0:
        raise ValueError("tokens_per_step must be positive.")

    total_steps = max(
        1,
        math.ceil(total_tokens / tokens_per_step),
    )

    warmup_steps = max(
        0,
        math.ceil(warmup_tokens / tokens_per_step),
    )

    base_lrs = [learning_rate for _ in optimizer.param_groups]

    return WarmupCosineScheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr=min_learning_rate,
        base_lrs=base_lrs,
    )


def build_scaler(
    device: str,
    amp_dtype: torch.dtype | None,
) -> torch.amp.GradScaler:
    """Create the AMP gradient scaler."""

    return torch.amp.GradScaler(
        device,
        enabled=amp_dtype == torch.float16,
    )


def build_model(
    gpt_config: GPTConfig,
    device: str,
) -> DecoderLab:
    """Construct a DecoderLab model."""

    return DecoderLab(gpt_config).to(device)


def build_optimizer(
    model: torch.nn.Module,
    train_config: TrainConfig,
    device: str,
) -> torch.optim.Optimizer:
    """Construct the optimizer."""

    return torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=train_config.betas,
        fused=device.startswith("cuda"),
    )


def maybe_compile(
    model: torch.nn.Module,
    enabled: bool,
    mode: str,
) -> torch.nn.Module:
    """Compile the model when requested."""

    if not enabled:
        return model

    return cast(
        torch.nn.Module,
        torch.compile(
            model,
            mode=mode,
            fullgraph=True,
        ),
    )


def build_hellaswag(train_config, tokenizer, block_size):
    if not train_config.hellaswag.enabled:
        return None
    from decoderlab.evaluation.hellaswag import HellaSwagEvaluator

    return HellaSwagEvaluator(train_config.hellaswag, tokenizer, block_size)
