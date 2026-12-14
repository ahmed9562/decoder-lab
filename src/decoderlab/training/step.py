"""Single optimizer-step implementation."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from decoderlab.runtime.precision import get_amp_dtype

from .context import TrainingContext


def apply_optimizer_step(optimizer, scaler) -> bool:
    """Observe scaler skip without interpreting optimizer.step's None return."""
    enabled = getattr(scaler, "is_enabled", lambda: False)()
    old_scale = scaler.get_scale() if enabled else None
    scaler.step(optimizer)
    scaler.update()
    return old_scale is None or scaler.get_scale() >= old_scale


def training_step(
    context: TrainingContext,
) -> torch.Tensor:
    """Execute one optimizer step.

    Returns:
        Average training loss across all microbatches.
    """

    model = context.model
    optimizer = context.optimizer
    scaler = context.scaler
    dataset = getattr(context, "batch_prefetch", None) or context.train_ds
    config = context.train_config
    device = context.device
    profiler = context.profiler if config.profile_performance else None
    scheduler = context.lr_scheduler

    amp_dtype = get_amp_dtype(device, precision=config.precision)

    if profiler is not None:
        profiler.start_training()

    optimizer.zero_grad(set_to_none=True)

    accumulation_steps = config.gradient_accumulation_steps

    # Accumulate loss on the device to avoid per-microbatch synchronization.
    loss_sum = torch.zeros(
        (),
        device=device,
        dtype=torch.float32,
    )

    # Mark the beginning of a new training iteration.
    if device.startswith("cuda"):
        torch.compiler.cudagraph_mark_step_begin()

    for microbatch_index in range(accumulation_steps):
        # Skip DDP gradient synchronization on all but the last
        # microbatch. For a normal model, use a no-op context.
        sync_context = (
            model.no_sync()
            if (
                isinstance(
                    model,
                    torch.nn.parallel.DistributedDataParallel,
                )
                and microbatch_index < accumulation_steps - 1
            )
            else nullcontext()
        )

        if profiler is not None:
            profiler.start_data()

        xb, yb = dataset.get_batch_on_cpu(
            config.batch_size,
        )

        if profiler is not None:
            profiler.stop_data()

        if profiler is not None:
            profiler.start_device_transfer()

        xb = xb.to(device)
        yb = yb.to(device)

        if profiler is not None:
            profiler.stop_device_transfer()

        # DDP requires both forward and backward to be inside no_sync().
        with sync_context:
            if profiler is not None:
                profiler.start_forward()

            with torch.autocast(
                device_type=device.split(":")[0],
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                _, loss = model(xb, yb, return_logits=False)

            loss_sum.add_(loss.detach().float())
            loss = loss / accumulation_steps

            if profiler is not None:
                profiler.stop_forward()

            if profiler is not None:
                profiler.start_backward()

            scaler.scale(loss).backward()

            if profiler is not None:
                profiler.stop_backward()

    if profiler is not None:
        profiler.start_optimizer()

    scaler.unscale_(optimizer)

    if config.gradient_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=config.gradient_clip_norm,
            foreach=device.startswith("cuda"),
        )

    # GradScaler.step returns optimizer.step's usual None even on success.
    # A scale decrease after update identifies its overflow skip (including fused AdamW).
    context.last_update_applied = apply_optimizer_step(optimizer, scaler)

    if profiler is not None:
        profiler.stop_optimizer()

    # The schedule remains consumed-token based, including overflowed batches.
    scheduler.step()

    if profiler is not None:
        profiler.stop_training()

    return (loss_sum / accumulation_steps).detach()
