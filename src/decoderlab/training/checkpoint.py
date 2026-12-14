"""Checkpoint handling."""

from __future__ import annotations

import torch.distributed as dist

from decoderlab.checkpoints.saving import (
    save_best_checkpoint as save_best_checkpoint_file,
)
from decoderlab.checkpoints.saving import save_checkpoint as save_checkpoint_file
from decoderlab.runtime.distributed import barrier
from decoderlab.runtime.rng import gather_rng
from decoderlab.training.logger import NullTrainingLogger, TrainingLogger

from .context import TrainingContext


def _write_outcome(error):
    message = [str(error) if error is not None else None]
    if dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(message, src=0)
    if message[0] is not None:
        raise RuntimeError("Checkpoint write failed: " + message[0]) from error


def save_best_checkpoint(
    context: TrainingContext,
) -> None:
    """Save the current model as the best checkpoint."""
    error = None
    if context.distributed.is_main_process:
        context.profiler.start_checkpoint()

        try:
            save_best_checkpoint_file(
                context.raw_model,
                context.out_dir,
                context.step,
                context.best_val_loss,
                tokenizer=context.tokenizer,
                gpt_config=context.gpt_config,
                train_config=context.train_config,
            )
        except Exception as exc:  # noqa: BLE001 - Broadcast any writer failure so peer ranks do not hang.
            error = exc

        context.profiler.stop_checkpoint()

    _write_outcome(error)
    barrier()


def save_training_checkpoint(
    context: TrainingContext,
    logger: TrainingLogger | NullTrainingLogger,
) -> None:
    """Save the complete training state."""
    # Every rank participates before rank zero writes the atomic snapshot.
    snapshots = gather_rng(context.device)
    error = None
    if context.distributed.is_main_process:
        context.profiler.start_checkpoint()

        try:
            save_checkpoint_file(
                context.raw_model,
                context.tokenizer,
                context.gpt_config,
                context.train_config,
                context.optimizer,
                context.lr_scheduler,
                context.scaler,
                context.out_dir,
                context.step,
                context.tokens_seen,
                context.best_val_loss,
                sampler_state=context.train_ds.state_dict(),
                rng_state_by_rank=snapshots,
                dataset_identity={
                    "train": getattr(context.train_ds, "identity", None),
                    "validation": getattr(context.val_ds, "identity", None),
                },
                optimizer_updates=context.state.optimizer_updates,
                skipped_updates=context.state.skipped_updates,
                update_accounting_source=context.state.update_accounting_source,
            )
        except Exception as exc:  # noqa: BLE001 - Broadcast any writer failure so peer ranks do not hang.
            error = exc

        context.profiler.stop_checkpoint()

        if error is None:
            logger.checkpoint(context=context, path=context.out_dir)

    _write_outcome(error)
    barrier()
