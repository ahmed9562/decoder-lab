"Factories for creating training components."

from __future__ import annotations

from pathlib import Path

import torch

from decoderlab.config import TrainConfig
from decoderlab.data.datasets import TextDataset, load_token_shards
from decoderlab.data.sampling import EpochDataset
from decoderlab.runtime.distributed import (
    DistributedContext,
)
from decoderlab.runtime.precision import get_amp_dtype as get_amp_dtype


def build_datasets(
    train_config: TrainConfig,
    block_size: int,
    vocab_size: int,
    distributed: DistributedContext | None = None,
    *,
    tokenizer=None,
) -> tuple[TextDataset, TextDataset]:
    """Load training and validation datasets."""

    data_dir = Path(train_config.tokens_path)

    from decoderlab.tokenizer.identity import tokenizer_sha256

    fingerprint = tokenizer_sha256(tokenizer) if tokenizer is not None else None
    train_identity, val_identity = {}, {}
    train_shards = load_token_shards(
        data_dir / "train",
        identity_out=train_identity,
        expected_tokenizer_sha256=fingerprint,
        expected_vocab_size=vocab_size,
        preload=train_config.preload,
        preload_workers=train_config.preload_workers,
    )

    val_shards = load_token_shards(
        data_dir / "validation",
        identity_out=val_identity,
        expected_tokenizer_sha256=fingerprint,
        expected_vocab_size=vocab_size,
        preload=train_config.preload,
        preload_workers=train_config.preload_workers,
    )

    sampling = train_config.sampling
    if sampling.seed is None:
        sampling.seed = train_config.seed
    train_ds: TextDataset
    if sampling.strategy == "epoch":
        train_ds = EpochDataset(
            train_shards,
            block_size,
            shuffle=sampling.shuffle,
            seed=sampling.seed,
            rank=distributed.rank if distributed else 0,
            world_size=distributed.world_size if distributed else 1,
        )
    else:
        train_ds = TextDataset(
            train_shards,
            block_size,
            rank=distributed.rank if distributed else 0,
            world_size=distributed.world_size if distributed else 1,
        )
    if sampling.strategy == "random" and train_config.prefetch_batches > 0:
        train_ds.batch_generator = torch.Generator().manual_seed(sampling.seed)
    val_ds = EpochDataset(
        val_shards,
        block_size,
        shuffle=False,
        rank=distributed.rank if distributed else 0,
        world_size=distributed.world_size if distributed else 1,
    )

    train_ds.identity, val_ds.identity = train_identity, val_identity
    return train_ds, val_ds
