"""Validation isolation and best-checkpoint orchestration on CPU."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from decoderlab.config import GPTConfig, HellaSwagConfig, TrainConfig
from decoderlab.data.sampling import EpochDataset
from decoderlab.training import evaluation
from decoderlab.training.context import TrainingContext


@pytest.mark.parametrize("training", [True, False])
def test_loss_validation_uses_independent_views_and_preserves_rng_and_mode(training):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            assert not self.training and torch.is_inference_mode_enabled()
            assert x.shape == y.shape == (2, 4)
            return None, y.float().mean()

    train = EpochDataset([np.arange(41)], 4, shuffle=True, seed=7)
    val = EpochDataset([np.arange(41) + 100], 4, shuffle=True, seed=11)
    train.get_batch_on_cpu(3)
    val.get_batch_on_cpu(1)
    before = train.state_dict(), val.state_dict()
    rng = torch.get_rng_state().clone()
    model = Model().train(training)
    scores = evaluation.estimate_loss(model, train, val, 2, 2, "cpu")
    assert scores == {"train": 8.5, "val": 108.5}
    assert (train.state_dict(), val.state_dict()) == before
    assert torch.equal(torch.get_rng_state(), rng)
    assert model.training is training


@pytest.mark.parametrize("result", ["better", "unchanged", "failure"])
def test_validation_updates_history_and_best_checkpoint_only_after_success(
    monkeypatch, result
):
    profiler = SimpleNamespace(start_evaluation=Mock(), stop_evaluation=Mock())
    context = cast(
        TrainingContext,
        SimpleNamespace(
            step=3,
            tokens_seen=96,
            best_val_loss=2.0,
            profiler=profiler,
            update_best_val_loss=Mock(),
        ),
    )
    history = {key: [] for key in ("step", "tokens", "train_loss", "val_loss")}
    logger = Mock()
    save, barrier = Mock(), Mock()
    monkeypatch.setattr(evaluation, "save_best_checkpoint", save)
    monkeypatch.setattr(evaluation, "barrier", barrier)
    losses = {"train": 1.0, "val": 1.5 if result == "better" else 2.0}
    monkeypatch.setattr(
        evaluation,
        "evaluate",
        Mock(
            side_effect=RuntimeError("evaluation failed")
            if result == "failure"
            else None,
            return_value=losses,
        ),
    )
    if result == "failure":
        with pytest.raises(RuntimeError, match="evaluation failed"):
            evaluation.run_evaluation(context, history, logger)
        assert all(not values for values in history.values())
        logger.evaluation.assert_not_called()
        barrier.assert_not_called()
    else:
        assert evaluation.run_evaluation(context, history, logger) == losses["val"]
        assert history == {
            "step": [3],
            "tokens": [96],
            "train_loss": [1.0],
            "val_loss": [losses["val"]],
        }
        logger.evaluation.assert_called_once_with(context=context, losses=losses)
        barrier.assert_called_once_with()
    profiler.start_evaluation.assert_called_once_with()
    profiler.stop_evaluation.assert_called_once_with()
    if result == "better":
        save.assert_called_once_with(context)
        logger.new_best.assert_called_once_with(context=context, val_loss=1.5)
        cast(Mock, context.update_best_val_loss).assert_called_once_with(1.5)
    else:
        save.assert_not_called()
        logger.new_best.assert_not_called()
        cast(Mock, context.update_best_val_loss).assert_not_called()


def test_evaluation_precision_override_routes_to_loss_and_benchmark(monkeypatch):
    import decoderlab.evaluation.hellaswag as hella
    import decoderlab.evaluation.service as module

    config = TrainConfig(eval_precision="auto")
    model = Mock()
    model.to.return_value = model
    tokenizer = Mock(vocab_size=32)
    monkeypatch.setattr(
        module,
        "load_best_model",
        lambda *a: (GPTConfig(vocab_size=32), config, tokenizer, {"model": {}}),
    )
    monkeypatch.setattr(module, "DecoderLab", Mock(return_value=model))
    monkeypatch.setattr(module, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(module, "build_datasets", lambda *a, **kw: ("train", "val"))
    loss = Mock(return_value={"val": 1.0})
    monkeypatch.setattr(module, "estimate_loss", loss)
    evaluator = Mock()
    evaluator.evaluate.return_value = {"accuracy": 0.25}
    monkeypatch.setattr(hella, "HellaSwagEvaluator", Mock(return_value=evaluator))
    module.evaluate_checkpoint("ckpt", hellaswag_path="he.jsonl")
    assert loss.call_args.kwargs["precision"] == "auto"
    assert evaluator.evaluate.call_args.kwargs["precision"] == "auto"
    loss.reset_mock()
    evaluator.reset_mock()
    module.evaluate_checkpoint("ckpt", hellaswag_path="he.jsonl", precision="fp32")
    assert loss.call_args.kwargs == {}
    assert evaluator.evaluate.call_args.kwargs == {}


EVALUATION_PATHS = [
    ("loss-only", False, {}, True, False),
    ("inherit-both", True, {}, True, True),
    ("disable-saved", True, {"hellaswag": False}, True, False),
    ("enable-saved-path", False, {"hellaswag": True}, True, True),
    ("path-enables", False, {"hellaswag_path": "new.jsonl"}, True, True),
    ("benchmark-only-disabled-saved", False, {"hellaswag_only": True}, False, True),
    ("benchmark-only-enabled-saved", True, {"hellaswag_only": True}, False, True),
    (
        "only-with-path",
        False,
        {"hellaswag_only": True, "hellaswag_path": "new.jsonl"},
        False,
        True,
    ),
    (
        "only-versus-disable",
        True,
        {"hellaswag_only": True, "hellaswag": False},
        None,
        None,
    ),
    (
        "path-versus-disable",
        True,
        {"hellaswag_path": "new.jsonl", "hellaswag": False},
        None,
        None,
    ),
    (
        "options-inherit-enabled",
        True,
        {"hellaswag_max_examples": 0, "hellaswag_batch_size": 7},
        True,
        True,
    ),
    ("options-inherit-disabled", False, {"hellaswag_batch_size": 7}, None, None),
    (
        "options-explicit-disabled",
        True,
        {"hellaswag": False, "hellaswag_max_examples": 0},
        None,
        None,
    ),
    (
        "only-ignores-loss-controls",
        False,
        {"hellaswag_only": True, "eval_iters": 0, "batch_size": 0},
        False,
        True,
    ),
]


@pytest.mark.parametrize(
    "name,saved,overrides,want_loss,want_benchmark,batching",
    [(*row, "per_example") for row in EVALUATION_PATHS]
    + [
        (*EVALUATION_PATHS[1], batching)
        for batching in ("cross_example", "length_bucketed")
    ],
    ids=[r[0] for r in EVALUATION_PATHS]
    + ["forward-cross-example", "forward-length-bucketed"],
)
def test_evaluation_decision_paths(
    name, saved, overrides, want_loss, want_benchmark, batching, monkeypatch
):
    import decoderlab.evaluation.hellaswag as benchmark_module
    import decoderlab.evaluation.service as module

    config = TrainConfig(
        hellaswag=HellaSwagConfig(enabled=saved, path="saved.jsonl", batching=batching)
    )
    tokenizer = Mock(vocab_size=32)
    model = Mock()
    model.to.return_value = model
    monkeypatch.setattr(
        module,
        "load_best_model",
        lambda *a: (GPTConfig(vocab_size=32), config, tokenizer, {"model": {}}),
    )
    monkeypatch.setattr(module, "DecoderLab", Mock(return_value=model))
    monkeypatch.setattr(module, "resolve_device", lambda d: "cpu")
    datasets = Mock(return_value=("train", "validation"))
    loss = Mock(return_value={"val": 1.5})
    evaluator = Mock()
    evaluator.evaluate.return_value = {"accuracy": 0.25}
    benchmark = Mock(return_value=evaluator)
    monkeypatch.setattr(module, "build_datasets", datasets)
    monkeypatch.setattr(module, "estimate_loss", loss)
    monkeypatch.setattr(benchmark_module, "HellaSwagEvaluator", benchmark)
    if want_loss is None:
        with pytest.raises(ValueError, match="conflicts|require"):
            module.evaluate_checkpoint("checkpoint", device="cpu", **overrides)
        datasets.assert_not_called()
        loss.assert_not_called()
        benchmark.assert_not_called()
        return
    result = module.evaluate_checkpoint("checkpoint", device="cpu", **overrides)
    assert datasets.call_count == loss.call_count == int(want_loss)
    assert benchmark.call_count == evaluator.evaluate.call_count == int(want_benchmark)
    assert ("val" in result) is want_loss
    assert ("hellaswag_accuracy" in result) is want_benchmark
    if want_benchmark:
        effective = benchmark.call_args.args[0]
        assert effective.enabled is True
        assert effective.path == overrides.get("hellaswag_path", "saved.jsonl")
        assert effective.batching == batching
        assert effective.max_examples == overrides.get("hellaswag_max_examples", 256)
        assert effective.batch_size == overrides.get("hellaswag_batch_size", 4)


@pytest.mark.parametrize("size", [None, 3])
def test_training_evaluation_resolves_batch_without_changing_training_size(
    monkeypatch, size
):
    import decoderlab.training.evaluation as module
    from decoderlab.training.context import TrainingContext

    config = TrainConfig(
        batch_size=8, eval_iters=7, eval_batch_size=size, eval_precision="auto"
    )
    context = Mock(
        spec=TrainingContext,
        train_config=config,
        raw_model=object(),
        train_ds=object(),
        val_ds=object(),
        device="cpu",
    )
    estimate = Mock(return_value={"val": 1.0})
    monkeypatch.setattr(module, "estimate_loss", estimate)
    assert module.evaluate(context) == {"val": 1.0}
    assert estimate.call_args.kwargs["batch_size"] == (8 if size is None else size)
    assert estimate.call_args.kwargs["eval_iters"] == 7
    assert config.batch_size == 8
    assert estimate.call_args.kwargs["precision"] == "auto"
