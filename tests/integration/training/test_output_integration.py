"""Dashboard placement and complete-step profiling regressions."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from decoderlab.observability.metrics import TrainingProfile, TrainingProfiler
from decoderlab.training.context import TrainingContext
from decoderlab.training.logger import NullTrainingLogger, TrainingLogger
from tests.helpers import context_for_dashboard


def test_scores_and_data_coverage_live_inside_existing_sections(tmp_path):
    context = context_for_dashboard()
    logger = TrainingLogger(tmp_path, profile_performance=True)
    logger._latest_train_loss = 1.25
    logger._latest_val_loss = 1.5
    logger._latest_eval_step = 4
    logger._latest_hellaswag = {
        "accuracy": 0.25,
        "accuracy_norm": 0.5,
        "examples": 256,
        "step": 3,
        "tokens_seen": 64,
    }
    logger._latest_performance = TrainingProfile(
        total_seconds=10, training_seconds=4, evaluation_seconds=3, hellaswag_seconds=2
    )
    try:
        lines = logger._build_dashboard(context=context, train_tokens=200)
    finally:
        logger.close()
    evaluation = lines.index("LATEST EVALUATION")
    performance = lines.index("LATEST PERFORMANCE")
    data = next(i for i, line in enumerate(lines) if line.startswith("Data pass"))
    remaining = next(i for i, line in enumerate(lines) if line.startswith("Remaining"))
    score = next(i for i, line in enumerate(lines) if line.startswith("  HellaSwag  :"))
    assert data < remaining < evaluation < score < performance
    assert lines[data].endswith("25.0%")
    assert "Sequences : 25/100 in epoch" in lines
    assert "  Loss step  : 4" in lines
    assert "  Hella data : 256 examples | step 3 | tokens 64" in lines
    assert "    Loss eval   : 1.00s" in lines
    assert "    HellaSwag   : 2.00s" in lines
    assert not any(line.startswith(("Data coverage:", "HellaSwag:")) for line in lines)


def test_running_benchmark_uses_dashboard_and_pending_loss_is_not_misleading(
    tmp_path, monkeypatch
):
    context = context_for_dashboard()
    logger = TrainingLogger(tmp_path)
    redraws = []
    monkeypatch.setattr(logger, "status", lambda **kwargs: redraws.append(kwargs))
    try:
        logger.hellaswag_started(context=context)
        lines = logger._build_dashboard(context=context, train_tokens=200)
        assert redraws == [{"context": context}]
        assert "  Hella status: evaluating step 5..." in lines
        assert "  Loss eval  : pending" in lines
        assert lines.index("  Hella status: evaluating step 5...") > lines.index(
            "LATEST EVALUATION"
        )
        logger.hellaswag_finished()
        assert logger._hellaswag_running_step is None
    finally:
        logger.close()


def test_benchmark_error_closes_timing_and_dashboard_phase():
    from decoderlab.training.evaluation import run_hellaswag_evaluation

    events = []

    class Logger(NullTrainingLogger):
        def hellaswag_started(self, **kwargs):
            events.append("start")

        def hellaswag_finished(self):
            events.append("finish")

    def fail(*args, **kwargs):
        raise RuntimeError("intentional")

    profiler = TrainingProfiler("cpu")
    profiler.start()
    context = cast(
        TrainingContext,
        SimpleNamespace(
            profiler=profiler,
            raw_model=None,
            device="cpu",
            distributed=SimpleNamespace(rank=0, world_size=1),
            hellaswag=SimpleNamespace(evaluate=fail),
            train_config=SimpleNamespace(eval_precision="fp32"),
        ),
    )
    with pytest.raises(RuntimeError, match="intentional"):
        run_hellaswag_evaluation(context, {}, Logger())
    assert events == ["start", "finish"]
    assert not profiler._hellaswag_timer.running
    assert not profiler._evaluation_timer.running
    from unittest.mock import Mock

    context = cast(Any, context)
    context.step, context.tokens_seen = 3, 96
    context.distributed = SimpleNamespace(rank=1, world_size=2)
    context.train_config.eval_precision = "auto"
    scores = {"accuracy": 0.25, "accuracy_norm": 0.5, "examples": 4}
    evaluator = Mock(return_value=scores)
    context.hellaswag.evaluate = evaluator
    history = {}
    assert run_hellaswag_evaluation(context, history, Logger()) == scores
    evaluator.assert_called_once_with(
        None, "cpu", rank=1, world_size=2, precision="auto"
    )
    assert history == {
        "hellaswag_step": [3],
        "hellaswag_tokens": [96],
        "hellaswag_accuracy": [0.25],
        "hellaswag_accuracy_norm": [0.5],
        "hellaswag_examples": [4],
    }
    profiler.stop()


@pytest.mark.parametrize("warmup", [0, 64])
def test_reporting_follows_evaluation_and_checkpoint_in_same_step(monkeypatch, warmup):
    from unittest.mock import Mock

    from decoderlab.training import loop

    events = []
    config = SimpleNamespace(
        profile_performance=True,
        eval_tokens=64,
        checkpoint_tokens=64,
        throughput_warmup_tokens=warmup,
        throughput_interval_tokens=64,
    )
    context = SimpleNamespace(
        train_config=config,
        step=0,
        tokens_seen=64,
        global_tokens_per_step=64,
        hellaswag=SimpleNamespace(config=SimpleNamespace(interval_tokens=64)),
    )

    def advance():
        context.step += 1
        context.tokens_seen += 64
        context.last_update_applied = None

    context.advance_step = advance

    class Performance:
        ready = True

        def __init__(self, *args):
            self.ready = warmup == 0

        def start_window(self):
            pass

        def record_step(self, *args):
            pass

        def maybe_start_after_warmup(self):
            events.append((context.step, "warmup_complete"))
            self.ready = True

        def should_report(self):
            return self.ready

        def report(self):
            events.append((context.step, "performance"))

        def finish(self):
            events.append((context.step, "final_performance"))

    monkeypatch.setattr(loop, "PerformanceTracker", Performance)

    def training_step(actual):
        actual.last_update_applied = actual.step == 1
        return torch.tensor(0.25)

    monkeypatch.setattr(loop, "training_step", training_step)

    class Live:
        def __init__(self, *, warmup_tokens, tokens_seen):
            assert warmup_tokens == 64 + warmup and tokens_seen == 64

        def record_step(self, tokens, cumulative):
            assert tokens == 64 and cumulative in (128, 192)
            return 13.5

    monkeypatch.setattr(loop, "LiveThroughput", Live)
    monkeypatch.setattr(
        loop, "run_evaluation", lambda *args: events.append((context.step, "loss"))
    )
    monkeypatch.setattr(
        loop,
        "run_hellaswag_evaluation",
        lambda *args: events.append((context.step, "hellaswag")),
    )
    monkeypatch.setattr(
        loop,
        "save_training_checkpoint",
        lambda *args: events.append((context.step, "checkpoint")),
    )
    logger = Mock(spec=NullTrainingLogger)
    skipped_at = []
    logger.optimizer_update_skipped.side_effect = lambda *, context: skipped_at.append(
        context.step
    )
    loop.run_training(cast(TrainingContext, context), 192, logger)
    logger.optimizer_update_skipped.assert_called_once_with(context=context)
    assert skipped_at == [1]
    assert logger.maybe_status.call_count == 2
    for call in logger.maybe_status.call_args_list:
        assert call.kwargs["context"] is context
        assert call.kwargs["train_tokens"] == 192
        assert call.kwargs["loss"].item() == 0.25
        assert call.kwargs["tokens_per_second"] == 13.5
    assert logger.status.call_count >= 1
    assert all(
        call.kwargs == {"context": context, "train_tokens": 192}
        for call in logger.status.call_args_list
    )
    first_report = "performance" if warmup == 0 else "warmup_complete"
    assert events == [
        (1, "loss"),
        (1, "hellaswag"),
        (1, "checkpoint"),
        (1, first_report),
        (2, "loss"),
        (2, "hellaswag"),
        (2, "checkpoint"),
        (2, "final_performance"),
    ]
