"""Restore training state and apply supported resume overrides."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from decoderlab.config import ResumeConfig, TrainConfig
from decoderlab.data.loading import build_datasets
from decoderlab.data.sampling import EpochDataset
from decoderlab.observability.metrics import ThroughputTracker, TrainingProfiler
from decoderlab.runtime.distributed import (
    DistributedContext,
    get_local_device,
    wrap_model,
)
from decoderlab.runtime.precision import get_amp_dtype
from decoderlab.training import factory as components
from decoderlab.training.context import (
    TrainingContext,
    TrainingState,
    parse_resume_state,
    restore_rng_state,
)


def apply_resume_overrides(
    train_config: TrainConfig,
    resume_config: ResumeConfig,
) -> None:
    """Apply settings that may change during resume."""

    from dataclasses import asdict, replace

    for name in (
        "gradient_clip_norm",
        "status_interval_seconds",
        "precision",
        "eval_precision",
    ):
        value = getattr(resume_config, name)
        if value is not None:
            setattr(train_config, name, value)

    changes = {
        key: value
        for key, value in asdict(resume_config.hellaswag).items()
        if value is not None
    }
    if changes:
        updated = replace(train_config.hellaswag, **changes)
        if not updated.enabled and any(key != "enabled" for key in changes):
            raise ValueError(
                "evaluation.hellaswag overrides require effectively enabled evaluation"
            )
        train_config.hellaswag = updated

    if resume_config.compile_mode is not None:
        train_config.compile_mode = resume_config.compile_mode
    if resume_config.compile_mode is not None and not (
        resume_config.compile
        if resume_config.compile is not None
        else train_config.compile
    ):
        raise ValueError("runtime.compile.mode requires enabled compilation")

    if resume_config.prefetch_batches is not None:
        train_config.prefetch_batches = resume_config.prefetch_batches

    if resume_config.preload_workers is not None:
        train_config.preload_workers = resume_config.preload_workers

    if resume_config.preload is not None:
        train_config.preload = resume_config.preload

    if resume_config.tokens_path is not None:
        train_config.tokens_path = resume_config.tokens_path
    if resume_config.eval_iters is not None:
        train_config.eval_iters = resume_config.eval_iters
    if resume_config.eval_batch_size is not None:
        train_config.eval_batch_size = resume_config.eval_batch_size

    if resume_config.compile is not None:
        train_config.compile = resume_config.compile


def create_resume_context(
    resume_config: ResumeConfig, distributed: DistributedContext
) -> TrainingContext:
    from decoderlab.checkpoints.loading import load_checkpoint
    from decoderlab.runtime.device import resolve_device
    from decoderlab.runtime.rng import set_seed

    """Restore context from a checkpoint."""

    checkpoint_dir = Path(resume_config.checkpoint_dir)

    if distributed.enabled:
        device = get_local_device()
    elif resume_config.device is not None:
        device = resolve_device(resume_config.device)
    else:
        device = None

    (
        gpt_config,
        train_config,
        tokenizer,
        raw_state,
    ) = load_checkpoint(checkpoint_dir)

    state = parse_resume_state(raw_state)

    if device is None:
        device = resolve_device(resume_config.device or train_config.device)

    set_seed(train_config.seed + distributed.rank)

    # Save the portable request; the actual per-rank device lives in context.
    train_config.device = resume_config.device or train_config.device
    train_config.out_dir = str(checkpoint_dir)
    train_config.tokenizer_path = str(checkpoint_dir / "tokenizer.json")

    apply_resume_overrides(
        train_config,
        resume_config,
    )

    train_ds, val_ds = build_datasets(
        train_config,
        gpt_config.block_size,
        tokenizer.vocab_size,
        distributed,
        tokenizer=tokenizer,
    )

    identities = raw_state.get("dataset_identity")
    if identities is not None:
        actual = {
            "train": getattr(train_ds, "identity", None),
            "validation": getattr(val_ds, "identity", None),
        }
        if identities != actual:
            raise ValueError("Resume dataset identity mismatch (content changed)")
    else:
        import warnings

        warnings.warn(
            "Legacy checkpoint has no dataset content identity; original data cannot be authenticated",
            RuntimeWarning,
            stacklevel=2,
        )

    hellaswag = components.build_hellaswag(
        train_config, tokenizer, gpt_config.block_size
    )

    raw_model = components.build_model(
        gpt_config,
        device,
    )

    raw_model.load_state_dict(state.model)

    optimizer = components.build_optimizer(
        raw_model,
        train_config,
        device,
    )

    optimizer.load_state_dict(state.optimizer)

    tokens_per_step = components.get_global_tokens_per_step(
        train_config, gpt_config, distributed
    )

    lr_resume = resume_config.lr_scheduler

    if lr_resume.reset:
        remaining_tokens = max(
            0,
            resume_config.train_tokens - state.tokens_seen,
        )

        lr_scheduler = components.build_lr_scheduler(
            optimizer,
            train_config,
            tokens_per_step,
            total_tokens=remaining_tokens,
            learning_rate=(
                lr_resume.learning_rate
                if lr_resume.learning_rate is not None
                else train_config.learning_rate
            ),
            warmup_tokens=(
                lr_resume.warmup_tokens
                if lr_resume.warmup_tokens is not None
                else train_config.lr_scheduler.warmup_tokens
            ),
            min_learning_rate=(
                lr_resume.min_learning_rate
                if lr_resume.min_learning_rate is not None
                else (train_config.lr_scheduler.min_learning_rate)
            ),
        )

    else:
        lr_scheduler = components.build_lr_scheduler(
            optimizer,
            train_config,
            tokens_per_step,
        )

        lr_scheduler.load_state_dict(state.lr_scheduler)

    if not lr_resume.reset:
        scheduler_state = lr_scheduler.state_dict()
        if lr_resume.learning_rate is not None:
            scheduler_state["base_lrs"] = [
                lr_resume.learning_rate for _ in optimizer.param_groups
            ]
        if lr_resume.min_learning_rate is not None:
            scheduler_state["min_lr"] = lr_resume.min_learning_rate
        if lr_resume.warmup_tokens is not None:
            scheduler_state["warmup_steps"] = math.ceil(
                lr_resume.warmup_tokens / tokens_per_step
            )
        lr_scheduler.load_state_dict(scheduler_state)

    train_config.train_tokens = resume_config.train_tokens
    if lr_resume.learning_rate is not None:
        train_config.learning_rate = lr_resume.learning_rate
    if lr_resume.warmup_tokens is not None:
        train_config.lr_scheduler.warmup_tokens = lr_resume.warmup_tokens
    if lr_resume.min_learning_rate is not None:
        train_config.lr_scheduler.min_learning_rate = lr_resume.min_learning_rate

    amp_dtype = get_amp_dtype(device, precision=train_config.precision)

    scaler = components.build_scaler(
        device,
        amp_dtype,
    )

    if amp_dtype == torch.float16 and state.scaler:
        scaler.load_state_dict(state.scaler)

    model = components.maybe_compile(
        raw_model,
        train_config.compile,
        train_config.compile_mode,
    )

    model = wrap_model(
        model,
        distributed,
    )

    sampler_state = raw_state.get("sampler_state")
    if isinstance(train_ds, EpochDataset) and sampler_state is None:
        raise ValueError("Epoch resume requires sampler state in the checkpoint")
    if sampler_state is not None:
        train_ds.load_state_dict(sampler_state)

    if state.optimizer_updates is None:
        values = {
            int(item["step"])
            for item in state.optimizer.get("state", {}).values()
            if "step" in item
        }
        # This is an inferred optimizer counter, not proof of historical skip causes.
        state.optimizer_updates = values.pop() if len(values) == 1 else None
        state.update_accounting_source = (
            "legacy_optimizer_state"
            if state.optimizer_updates is not None
            else "unknown"
        )
    restore_rng_state(
        state, rank=distributed.rank, world_size=distributed.world_size, device=device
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
        out_dir=checkpoint_dir,
        distributed=distributed,
        state=TrainingState(
            step=state.completed_step,
            tokens_seen=state.tokens_seen,
            best_val_loss=state.best_val_loss,
            optimizer_updates=state.optimizer_updates,
            skipped_updates=state.skipped_updates,
            update_accounting_source=state.update_accounting_source,
        ),
        throughput=ThroughputTracker(device),
        profiler=TrainingProfiler(device),
    )
