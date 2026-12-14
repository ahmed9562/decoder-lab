"""Training state and context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from decoderlab.data.prefetch import BatchPrefetcher
    from decoderlab.evaluation.hellaswag import HellaSwagEvaluator

from decoderlab.data.datasets import TextDataset
from decoderlab.observability.metrics import ThroughputTracker, TrainingProfiler
from decoderlab.runtime.distributed import DistributedContext

from ..config import (
    GPTConfig,
    TrainConfig,
)
from ..model import DecoderLab
from ..tokenizer import Tokenizer
from .lr_scheduler import (
    WarmupCosineScheduler,
)


@dataclass
class ResumeState:
    """State restored from a training checkpoint."""

    model: dict[str, Any]
    optimizer: dict[str, Any]
    lr_scheduler: dict[str, Any]
    scaler: dict[str, Any]

    completed_step: int
    tokens_seen: int
    best_val_loss: float

    rng_state: torch.Tensor | None
    cuda_rng_state: list[torch.Tensor] | None
    rng_state_by_rank: list | None = None
    optimizer_updates: int | None = None
    skipped_updates: int | None = None
    update_accounting_source: str = "unknown"


@dataclass
class TrainingState:
    """Mutable state that changes during training."""

    step: int
    tokens_seen: int
    best_val_loss: float
    optimizer_updates: int | None = 0
    skipped_updates: int | None = 0
    update_accounting_source: str = "tracked"


@dataclass
class TrainingContext:
    """All dependencies required by the training system."""

    model: torch.nn.Module
    raw_model: DecoderLab

    optimizer: torch.optim.Optimizer
    lr_scheduler: WarmupCosineScheduler
    scaler: torch.amp.GradScaler

    tokenizer: Tokenizer

    gpt_config: GPTConfig
    train_config: TrainConfig

    train_ds: TextDataset
    val_ds: TextDataset

    device: str
    out_dir: Path

    distributed: DistributedContext

    state: TrainingState

    throughput: ThroughputTracker
    profiler: TrainingProfiler
    hellaswag: HellaSwagEvaluator | None = None
    batch_prefetch: BatchPrefetcher | None = None
    last_update_applied: bool | None = None

    @property
    def step(self) -> int:
        """Current optimizer step."""

        return self.state.step

    @property
    def tokens_seen(self) -> int:
        """Number of tokens processed."""

        return self.state.tokens_seen

    @property
    def best_val_loss(self) -> float:
        """Best validation loss."""

        return self.state.best_val_loss

    @property
    def local_tokens_per_step(self) -> int:
        """Number of tokens processed by this process per optimizer step."""

        return (
            self.train_config.batch_size
            * self.train_config.gradient_accumulation_steps
            * self.gpt_config.block_size
        )

    @property
    def global_tokens_per_step(self) -> int:
        """Number of tokens processed globally per optimizer step."""

        return self.local_tokens_per_step * self.distributed.world_size

    def advance_step(self) -> None:
        """Advance the training state by one global optimizer step."""

        self.state.step += 1
        self.state.tokens_seen += self.global_tokens_per_step
        if self.last_update_applied is not None:
            if self.last_update_applied and self.state.optimizer_updates is not None:
                self.state.optimizer_updates += 1
            if not self.last_update_applied and self.state.skipped_updates is not None:
                self.state.skipped_updates += 1
        self.last_update_applied = None

    def update_best_val_loss(
        self,
        value: float,
    ) -> None:
        """Update the best validation loss."""

        self.state.best_val_loss = value


def parse_resume_state(
    state: dict[str, Any],
) -> ResumeState:
    """Convert raw checkpoint state into ResumeState."""

    return ResumeState(
        rng_state_by_rank=state.get("rng_state_by_rank"),
        optimizer_updates=state.get("optimizer_updates"),
        skipped_updates=state.get("skipped_updates"),
        update_accounting_source=state.get("update_accounting_source", "unknown"),
        model=state["model"],
        optimizer=state["optimizer"],
        lr_scheduler=state["lr_scheduler"],
        scaler=state["scaler"],
        completed_step=state["completed_step"],
        tokens_seen=state["tokens_seen"],
        best_val_loss=state["best_val_loss"],
        rng_state=state.get("rng_state"),
        cuda_rng_state=state.get("cuda_rng_state"),
    )


def restore_rng_state(
    state: ResumeState,
    *,
    rank=0,
    world_size=1,
    device="cpu",
) -> None:
    """Restore the selected rank; legacy files cannot promise exact DDP RNG."""
    from decoderlab.runtime.rng import restore_rank_rng, warn_legacy_rng

    if state.rng_state_by_rank is not None:
        restore_rank_rng(state.rng_state_by_rank, rank, world_size, device)
        return
    if world_size > 1:
        warn_legacy_rng()

    if state.rng_state is not None:
        torch.set_rng_state(state.rng_state.cpu())

    if state.cuda_rng_state is not None and str(device).startswith("cuda"):
        local_index = torch.device(device).index or 0
        torch.cuda.set_rng_state(
            state.cuda_rng_state[local_index].cpu(), torch.device(device)
        )
