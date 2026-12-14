"""Public DecoderLab training API."""

from __future__ import annotations

from decoderlab.config import (
    GPTConfig,
    ResumeConfig,
    TrainConfig,
)
from decoderlab.runtime.distributed import (
    DistributedContext,
    create_distributed_context,
    destroy_ddp,
)
from decoderlab.training.initialization import create_fresh_context
from decoderlab.training.logger import (
    NullTrainingLogger,
    TrainingLogger,
)
from decoderlab.training.resume import create_resume_context

from .loop import (
    run_training,
)


def train(
    gpt_config: GPTConfig | None = None,
    train_config: TrainConfig | None = None,
    resume_config: ResumeConfig | None = None,
    distributed: DistributedContext | None = None,
) -> dict[str, list[float]]:
    """Start a fresh training run or resume an existing run.

    Distributed execution is automatically initialized when the
    function is called without an existing DistributedContext.

    Normal single-process execution remains unchanged.
    """

    resume_request = resume_config
    fresh_request: tuple[GPTConfig, TrainConfig] | None = None
    if resume_request is not None:
        if gpt_config is not None:
            raise ValueError("gpt_config must be None when resuming.")
        if train_config is not None:
            raise ValueError("train_config must be None when resuming.")
    else:
        if gpt_config is None:
            raise ValueError("gpt_config is required for a fresh run.")
        if train_config is None:
            raise ValueError("train_config is required for a fresh run.")
        fresh_request = (gpt_config, train_config)

    # --------------------------------------------------------
    # Distributed initialization
    # --------------------------------------------------------

    owns_distributed_context = distributed is None

    if distributed is None:
        distributed = create_distributed_context()

    try:
        # ----------------------------------------------------
        # Resume
        # ----------------------------------------------------

        if resume_request is not None:
            context = create_resume_context(
                resume_request,
                distributed,
            )

            if distributed.is_main_process:
                logger = TrainingLogger(
                    context.out_dir,
                    status_interval_seconds=context.train_config.status_interval_seconds,
                    rank=distributed.rank,
                    profile_performance=(context.train_config.profile_performance),
                )
            else:
                logger = NullTrainingLogger()

            global_tokens_per_step = context.global_tokens_per_step

            try:
                logger.run_start(
                    context=context,
                    train_tokens=resume_request.train_tokens,
                    tokens_per_step=global_tokens_per_step,
                )
                logger.resume(
                    context=context,
                )

                history = run_training(
                    context,
                    resume_request.train_tokens,
                    logger,
                )

                logger.complete(
                    context=context,
                )

                return history

            finally:
                logger.close()

        # ----------------------------------------------------
        # Fresh training
        # ----------------------------------------------------

        assert fresh_request is not None
        fresh_gpt_config, fresh_train_config = fresh_request
        context = create_fresh_context(
            fresh_gpt_config,
            fresh_train_config,
            distributed,
        )

        if distributed.is_main_process:
            logger = TrainingLogger(
                context.out_dir,
                status_interval_seconds=context.train_config.status_interval_seconds,
                rank=distributed.rank,
                profile_performance=(context.train_config.profile_performance),
            )
        else:
            logger = NullTrainingLogger()

        global_tokens_per_step = context.global_tokens_per_step

        try:
            logger.run_start(
                context=context,
                train_tokens=fresh_train_config.train_tokens,
                tokens_per_step=global_tokens_per_step,
            )

            history = run_training(
                context,
                fresh_train_config.train_tokens,
                logger,
            )

            logger.complete(
                context=context,
            )

            return history

        finally:
            logger.close()

    finally:
        # Only destroy the process group if this function created it.
        if owns_distributed_context:
            destroy_ddp()
