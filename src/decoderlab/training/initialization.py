"""Assemble a fresh training session from reusable components."""

from __future__ import annotations

from pathlib import Path

from decoderlab.config import GPTConfig, TrainConfig
from decoderlab.data.loading import build_datasets
from decoderlab.observability.metrics import ThroughputTracker, TrainingProfiler
from decoderlab.runtime.distributed import (
    DistributedContext,
    get_local_device,
    wrap_model,
)
from decoderlab.runtime.precision import get_amp_dtype
from decoderlab.tokenizer import load_tokenizer
from decoderlab.training import factory as components
from decoderlab.training.context import (
    TrainingContext,
    TrainingState,
)


def create_fresh_context(
    gpt_config: GPTConfig,
    train_config: TrainConfig,
    distributed: DistributedContext,
) -> TrainingContext:
    from decoderlab.runtime.device import resolve_device
    from decoderlab.runtime.rng import set_seed

    """Create context for a fresh training run."""

    set_seed(train_config.seed + distributed.rank)

    if distributed.enabled:
        device = get_local_device()
    else:
        device = resolve_device(train_config.device)

    tokenizer = load_tokenizer(train_config.tokenizer_path)

    gpt_config.vocab_size = tokenizer.vocab_size

    train_ds, val_ds = build_datasets(
        train_config,
        gpt_config.block_size,
        tokenizer.vocab_size,
        distributed,
        tokenizer=tokenizer,
    )

    hellaswag = components.build_hellaswag(
        train_config, tokenizer, gpt_config.block_size
    )

    raw_model = components.build_model(
        gpt_config,
        device,
    )

    optimizer = components.build_optimizer(
        raw_model,
        train_config,
        device,
    )

    tokens_per_step = components.get_global_tokens_per_step(
        train_config, gpt_config, distributed
    )

    lr_scheduler = components.build_lr_scheduler(
        optimizer,
        train_config,
        tokens_per_step,
    )

    amp_dtype = get_amp_dtype(device, precision=train_config.precision)

    scaler = components.build_scaler(
        device,
        amp_dtype,
    )

    model = components.maybe_compile(
        raw_model,
        train_config.compile,
        train_config.compile_mode,
    )

    model = wrap_model(
        model,
        distributed,
    )

    return TrainingContext(
        hellaswag=hellaswag,
        model=model,
        raw_model=raw_model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        scaler=scaler,
        tokenizer=tokenizer,
        gpt_config=gpt_config,
        train_config=train_config,
        train_ds=train_ds,
        val_ds=val_ds,
        device=device,
        out_dir=Path(train_config.out_dir),
        distributed=distributed,
        state=TrainingState(
            step=0,
            tokens_seen=0,
            best_val_loss=float("inf"),
        ),
        throughput=ThroughputTracker(device),
        profiler=TrainingProfiler(device),
    )
