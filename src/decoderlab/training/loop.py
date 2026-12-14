"""Main DecoderLab training loop."""

from __future__ import annotations

from decoderlab.training.logger import NullTrainingLogger, TrainingLogger

from .checkpoint import (
    save_training_checkpoint,
)
from .context import TrainingContext
from .evaluation import run_evaluation, run_hellaswag_evaluation
from .performance import LiveThroughput, PerformanceTracker
from .scheduling import TokenScheduler, get_next_boundary
from .step import training_step


def create_history() -> dict[str, list[float]]:
    """Create empty training history."""

    return {
        "step": [],
        "tokens": [],
        "train_loss": [],
        "val_loss": [],
    }


def run_training(
    context: TrainingContext,
    train_tokens: int,
    logger: TrainingLogger | NullTrainingLogger,
) -> dict[str, list[float]]:
    """Execute training until the token budget is reached."""

    capacity = getattr(context.train_config, "prefetch_batches", 0)
    if capacity == 0 or context.tokens_seen >= train_tokens:
        return _run_training(context, train_tokens, logger)
    from decoderlab.data.prefetch import BatchPrefetcher

    prefetch = BatchPrefetcher(
        context.train_ds, context.train_config.batch_size, capacity
    )
    context.batch_prefetch = prefetch
    try:
        return _run_training(context, train_tokens, logger)
    finally:
        prefetch.close()
        context.batch_prefetch = None


def _run_training(context, train_tokens, logger):
    config = context.train_config

    history = create_history()
    benchmark = context.hellaswag
    next_hellaswag = (
        get_next_boundary(context.tokens_seen, benchmark.config.interval_tokens)
        if benchmark is not None
        else None
    )

    scheduler = TokenScheduler.create(
        current_tokens=context.tokens_seen,
        eval_interval=config.eval_tokens,
        checkpoint_interval=config.checkpoint_tokens,
    )

    live_throughput = LiveThroughput(
        warmup_tokens=(context.tokens_seen + config.throughput_warmup_tokens),
        tokens_seen=context.tokens_seen,
    )

    performance = None
    if config.profile_performance:
        performance = PerformanceTracker(
            context,
            logger,
        )

        if performance.ready:
            performance.start_window()

    while context.tokens_seen < train_tokens:
        # ----------------------------------------------------
        # One optimizer step
        # ----------------------------------------------------

        loss = training_step(context)

        applied = getattr(context, "last_update_applied", None)
        context.advance_step()
        if applied is False:
            logger.optimizer_update_skipped(context=context)

        live_tokens_per_second = live_throughput.record_step(
            context.global_tokens_per_step,
            context.tokens_seen,
        )

        # ----------------------------------------------------
        # Performance accounting
        # ----------------------------------------------------

        if performance is not None:
            performance.record_step(context.global_tokens_per_step)

        # ----------------------------------------------------
        # Live dashboard
        #
        # Periodic updates show training progress; due evaluations, checkpointing
        # and performance reporting below are consolidated into one later redraw.
        # ----------------------------------------------------

        logger.maybe_status(
            context=context,
            train_tokens=train_tokens,
            loss=loss,
            tokens_per_second=live_tokens_per_second,
        )

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        status_changed = False
        if scheduler.should_evaluate(
            context.tokens_seen,
            train_tokens,
        ):
            run_evaluation(
                context,
                history,
                logger,
            )

            scheduler.advance_evaluation(context.tokens_seen)

            status_changed = True

        if (
            benchmark is not None
            and next_hellaswag is not None
            and (
                context.tokens_seen >= next_hellaswag
                or context.tokens_seen >= train_tokens
            )
        ):
            run_hellaswag_evaluation(context, history, logger)
            next_hellaswag = get_next_boundary(
                context.tokens_seen, benchmark.config.interval_tokens
            )
            status_changed = True

        # ----------------------------------------------------
        # Checkpoint
        # ----------------------------------------------------

        if scheduler.should_checkpoint(
            context.tokens_seen,
            train_tokens,
        ):
            save_training_checkpoint(
                context,
                logger,
            )

            scheduler.advance_checkpoint(context.tokens_seen)

            status_changed = True

        # Close a window only after all work at this token boundary. At run end,
        # finish() closes this same window, avoiding an empty trailing report.
        if (
            performance is not None
            and performance.should_report()
            and context.tokens_seen < train_tokens
        ):
            performance.report()
            status_changed = True

        # Warmup excludes complete steps, including their evaluation/checkpoint
        # work. Never start an empty measurement window at run completion.
        if (
            performance is not None
            and not performance.ready
            and context.tokens_seen < train_tokens
        ):
            performance.maybe_start_after_warmup()

        if status_changed and context.tokens_seen < train_tokens:
            logger.status(context=context, train_tokens=train_tokens)

    # --------------------------------------------------------
    # Final performance
    # --------------------------------------------------------

    if performance is not None:
        performance.finish()

    # --------------------------------------------------------
    # Final dashboard refresh
    # --------------------------------------------------------

    logger.status(
        context=context,
        train_tokens=train_tokens,
    )

    return history
