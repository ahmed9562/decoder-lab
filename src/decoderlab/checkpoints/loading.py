"""Read and validate checkpoint artifacts without constructing a training session."""

from __future__ import annotations

from pathlib import Path

import torch

from decoderlab.checkpoints.io import (
    artifact_paths,
)
from decoderlab.config import GPTConfig, TrainConfig, load_checkpoint_config
from decoderlab.runtime.device import resolve_device
from decoderlab.tokenizer import Tokenizer, load_tokenizer
from decoderlab.tokenizer.identity import tokenizer_sha256


def load_checkpoint(
    checkpoint_dir: str | Path,
    device: str = "auto",
) -> tuple[
    GPTConfig,
    TrainConfig,
    Tokenizer,
    dict,
]:
    """Load checkpoint configuration, tokenizer, and training state."""

    ckpt = Path(checkpoint_dir)
    checkpoint = torch.load(ckpt / "latest.pt", map_location="cpu", weights_only=True)
    config_path, tokenizer_path = artifact_paths(ckpt, checkpoint)
    gpt_config, train_config = load_checkpoint_config(config_path)
    device = resolve_device(device)

    tokenizer = load_tokenizer(tokenizer_path)

    if gpt_config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Vocabulary size mismatch: "
            f"GPTConfig has {gpt_config.vocab_size}, "
            f"but tokenizer has {tokenizer.vocab_size}."
        )

    if (
        checkpoint.get("tokenizer_sha256") is not None
        and tokenizer_sha256(tokenizer) != checkpoint["tokenizer_sha256"]
    ):
        raise ValueError("Checkpoint tokenizer identity mismatch")

    training_state = {
        "rng_state_by_rank": checkpoint.get("rng_state_by_rank"),
        "dataset_identity": checkpoint.get("dataset_identity"),
        "optimizer_updates": checkpoint.get("optimizer_updates"),
        "skipped_updates": checkpoint.get("skipped_updates"),
        "update_accounting_source": checkpoint.get(
            "update_accounting_source", "unknown"
        ),
        "sampler_state": checkpoint.get("sampler_state"),
        "model": checkpoint["model"],
        "optimizer": checkpoint["optimizer"],
        "lr_scheduler": checkpoint["lr_scheduler"],
        "scaler": checkpoint["scaler"],
        "rng_state": checkpoint.get("rng_state"),
        "cuda_rng_state": checkpoint.get("cuda_rng_state"),
        "completed_step": checkpoint["completed_step"],
        "tokens_seen": checkpoint.get("tokens_seen", 0),
        "best_val_loss": checkpoint["best_val_loss"],
    }

    return (
        gpt_config,
        train_config,
        tokenizer,
        training_state,
    )


def load_best_model(
    checkpoint_dir: str | Path,
    device: str = "auto",
) -> tuple[
    GPTConfig,
    TrainConfig,
    Tokenizer,
    dict,
]:
    """Load the best model checkpoint for inference."""

    ckpt = Path(checkpoint_dir)
    checkpoint = torch.load(ckpt / "best.pt", map_location="cpu", weights_only=True)
    config_path, tokenizer_path = artifact_paths(ckpt, checkpoint)
    gpt_config, train_config = load_checkpoint_config(config_path)
    device = resolve_device(device)

    tokenizer = load_tokenizer(tokenizer_path)

    if gpt_config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Vocabulary size mismatch: "
            f"GPTConfig has {gpt_config.vocab_size}, "
            f"but tokenizer has {tokenizer.vocab_size}."
        )

    if (
        checkpoint.get("tokenizer_sha256") is not None
        and tokenizer_sha256(tokenizer) != checkpoint["tokenizer_sha256"]
    ):
        raise ValueError("Checkpoint tokenizer identity mismatch")

    return (
        gpt_config,
        train_config,
        tokenizer,
        checkpoint,
    )
