"""Serialize model and training state with immutable sidecars and atomic writes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from decoderlab.checkpoints.io import (
    atomic_write,
    refresh_root_artifacts,
    snapshot_artifacts,
)
from decoderlab.config import GPTConfig, TrainConfig
from decoderlab.model import DecoderLab
from decoderlab.runtime.rng import capture_rng
from decoderlab.tokenizer import Tokenizer
from decoderlab.tokenizer.identity import tokenizer_sha256

if TYPE_CHECKING:
    from decoderlab.training.lr_scheduler import WarmupCosineScheduler


def save_checkpoint(
    model: DecoderLab,
    tokenizer: Tokenizer,
    gpt_config: GPTConfig,
    train_config: TrainConfig,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: WarmupCosineScheduler,
    scaler: torch.amp.GradScaler,
    out_dir: str | Path,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    sampler_state: dict | None = None,
    *,
    rng_state_by_rank: list | None = None,
    dataset_identity: dict | None = None,
    optimizer_updates: int | None = None,
    skipped_updates: int | None = None,
    update_accounting_source: str = "unknown",
) -> None:
    if gpt_config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Vocabulary size mismatch: "
            f"GPTConfig has {gpt_config.vocab_size}, "
            f"but tokenizer has {tokenizer.vocab_size}."
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_to_save = getattr(model, "_orig_mod", model)

    refs = snapshot_artifacts(
        out, gpt_config, train_config, tokenizer, model_to_save.device
    )
    snapshots = (
        rng_state_by_rank
        if rng_state_by_rank is not None
        else [capture_rng(str(model_to_save.device))]
    )
    checkpoint = {
        "format_version": 2,
        "artifact_files": refs,
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "dataset_identity": dataset_identity,
        "rng_state_by_rank": snapshots,
        "optimizer_updates": optimizer_updates,
        "skipped_updates": skipped_updates,
        "update_accounting_source": update_accounting_source,
        "model": model_to_save.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "sampler_state": sampler_state,
        # Random-number-generator state.
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": None,  # v2 uses rank-local snapshots above.
        # Global training state.
        "completed_step": step,
        "tokens_seen": tokens_seen,
        # Best validation result seen so far.
        "best_val_loss": best_val_loss,
    }

    atomic_write(out / "latest.pt", lambda p: torch.save(checkpoint, p))
    refresh_root_artifacts(out, refs)


def save_best_checkpoint(
    model: DecoderLab,
    out_dir: str | Path,
    step: int,
    best_val_loss: float,
    *,
    tokenizer=None,
    gpt_config=None,
    train_config=None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_to_save = getattr(model, "_orig_mod", model)

    checkpoint = {
        "model": model_to_save.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
    }

    refs = None
    if tokenizer is not None:
        refs = snapshot_artifacts(
            out, gpt_config, train_config, tokenizer, model_to_save.device
        )
        checkpoint.update(
            format_version=2,
            artifact_files=refs,
            tokenizer_sha256=tokenizer_sha256(tokenizer),
        )
    atomic_write(out / "best.pt", lambda p: torch.save(checkpoint, p))
    if refs is not None:
        refresh_root_artifacts(out, refs)

    """print(
        f"Best model saved at step {step} "
        f"(val loss {best_val_loss:.4f})"
    )"""
