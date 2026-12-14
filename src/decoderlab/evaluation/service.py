"Evaluate a saved best model on prepared data, HellaSwag, or both."

from __future__ import annotations

from typing import Any

from decoderlab.checkpoints.loading import load_best_model
from decoderlab.data.loading import build_datasets
from decoderlab.evaluation.validation import estimate_loss
from decoderlab.model import DecoderLab
from decoderlab.runtime.device import resolve_device
from decoderlab.runtime.precision import get_amp_dtype


def evaluate_checkpoint(
    checkpoint_dir: str,
    *,
    tokens_path: str | None = None,
    device: str = "auto",
    eval_iters: int | None = None,
    batch_size: int | None = None,
    hellaswag: bool | None = None,
    hellaswag_path: str | None = None,
    hellaswag_max_examples: int | None = None,
    hellaswag_batch_size: int | None = None,
    hellaswag_only: bool = False,
    hellaswag_batching: str | None = None,
    precision: str | None = None,
) -> dict[str, float | int]:
    if hellaswag_only and hellaswag is False:
        raise ValueError("--hellaswag-only conflicts with --no-hellaswag")
    if hellaswag_path is not None and hellaswag is False:
        raise ValueError("--hellaswag-path conflicts with --no-hellaswag")
    if not hellaswag_only and (
        (eval_iters is not None and eval_iters < 1)
        or (batch_size is not None and batch_size < 1)
    ):
        raise ValueError("Evaluation iterations and batch size must be positive")
    resolved = resolve_device(device)
    if precision is not None:
        get_amp_dtype(resolved, precision=precision)

    model_config, config, tokenizer, state = load_best_model(checkpoint_dir)
    if tokens_path is not None:
        config.tokens_path = tokens_path
    from dataclasses import replace

    overrides = {}
    if hellaswag_only:
        overrides["enabled"] = True
    elif hellaswag is not None:
        overrides["enabled"] = hellaswag
    if hellaswag_path is not None:
        overrides.update(path=hellaswag_path, enabled=True)
    if hellaswag_max_examples is not None:
        overrides["max_examples"] = hellaswag_max_examples
    if hellaswag_batch_size is not None:
        overrides["batch_size"] = hellaswag_batch_size
    if hellaswag_batching is not None:
        overrides["batching"] = hellaswag_batching
    benchmark_config = replace(config.hellaswag, **overrides)
    if not benchmark_config.enabled and any(
        key not in {"enabled"} for key in overrides
    ):
        raise ValueError("HellaSwag scoring options require an enabled benchmark")
    effective_precision = config.eval_precision if precision is None else precision
    precision_options: dict[str, Any] = (
        {"precision": effective_precision} if effective_precision != "fp32" else {}
    )
    if precision is None:
        get_amp_dtype(resolved, precision=effective_precision)
    model = DecoderLab(model_config).to(resolved)
    model.load_state_dict(state["model"])
    losses = {}
    if not hellaswag_only:
        train_ds, val_ds = build_datasets(
            config, model_config.block_size, tokenizer.vocab_size, tokenizer=tokenizer
        )
        losses = estimate_loss(
            model,
            train_ds,
            val_ds,
            config.eval_iters if eval_iters is None else eval_iters,
            batch_size
            if batch_size is not None
            else (
                config.eval_batch_size
                if config.eval_batch_size is not None
                else config.batch_size
            ),
            resolved,
            **precision_options,
        )
    if benchmark_config.enabled:
        from decoderlab.evaluation.hellaswag import HellaSwagEvaluator

        scores = HellaSwagEvaluator(
            benchmark_config, tokenizer, model_config.block_size
        ).evaluate(
            model,
            resolved,
            **precision_options,
        )
        losses.update({"hellaswag_" + key: value for key, value in scores.items()})
    return losses
