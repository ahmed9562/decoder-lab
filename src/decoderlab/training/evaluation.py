"""Model evaluation."""

from __future__ import annotations

from decoderlab.evaluation.validation import estimate_loss as estimate_loss
from decoderlab.runtime.distributed import barrier
from decoderlab.training.logger import NullTrainingLogger, TrainingLogger

from .checkpoint import save_best_checkpoint
from .context import TrainingContext


def evaluate(
    context: TrainingContext,
) -> dict[str, float]:
    """Evaluate the current model."""

    config = context.train_config

    return estimate_loss(
        model=context.raw_model,
        train_ds=context.train_ds,
        val_ds=context.val_ds,
        eval_iters=config.eval_iters,
        batch_size=config.eval_batch_size
        if config.eval_batch_size is not None
        else config.batch_size,
        device=context.device,
        **(
            {"precision": config.eval_precision}
            if config.eval_precision != "fp32"
            else {}
        ),
    )


def run_evaluation(
    context: TrainingContext,
    history: dict[str, list[float]],
    logger: TrainingLogger | NullTrainingLogger,
) -> float:
    """Evaluate and update training history."""

    context.profiler.start_evaluation()
    try:
        losses = evaluate(context)
    finally:
        context.profiler.stop_evaluation()

    history["step"].append(context.step)

    history["tokens"].append(context.tokens_seen)

    history["train_loss"].append(losses["train"])

    history["val_loss"].append(losses["val"])

    logger.evaluation(context=context, losses=losses)

    val_loss = losses["val"]

    if val_loss < context.best_val_loss:
        context.update_best_val_loss(val_loss)

        save_best_checkpoint(context)

        logger.new_best(context=context, val_loss=val_loss)
    barrier()
    return val_loss


def run_hellaswag_evaluation(context: TrainingContext, history, logger) -> dict:
    """Run the optional benchmark without touching loss-based checkpoint selection."""
    if context.hellaswag is None:
        return {}
    logger.hellaswag_started(context=context)
    context.profiler.start_hellaswag()
    try:
        scores = context.hellaswag.evaluate(
            context.raw_model,
            context.device,
            rank=context.distributed.rank,
            world_size=context.distributed.world_size,
            **(
                {"precision": context.train_config.eval_precision}
                if context.train_config.eval_precision != "fp32"
                else {}
            ),
        )
    finally:
        context.profiler.stop_hellaswag()
        logger.hellaswag_finished()
    for key, value in (
        ("hellaswag_step", context.step),
        ("hellaswag_tokens", context.tokens_seen),
        ("hellaswag_accuracy", scores["accuracy"]),
        ("hellaswag_accuracy_norm", scores["accuracy_norm"]),
        ("hellaswag_examples", scores["examples"]),
    ):
        history.setdefault(key, []).append(value)
    logger.hellaswag(context=context, scores=scores)
    return scores
