"""Operational telemetry contracts, using CPU clocks and simulated CUDA events."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from typing import cast

import pytest

from decoderlab.observability import metrics
from decoderlab.observability.metrics import (
    ThroughputMetrics,
    TrainingProfile,
    TrainingProfiler,
)
from decoderlab.training.context import TrainingContext
from decoderlab.training.logger import TrainingLogger


def test_profile_preserves_gpu_boundaries_and_resolves_after_sync(monkeypatch):
    """Simulate events, not GPU timing: detect extra/missing synchronizations."""
    calls = []
    clock = [0.0]

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            calls.append("record")

        def elapsed_time(self, other):
            calls.append("resolve")
            return 250.0

    monkeypatch.setattr(metrics.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(metrics.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(metrics.torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(metrics.torch.cuda, "Event", Event)
    profiler = TrainingProfiler("cuda:1")
    profiler.start()
    clock[0] = 1
    profiler.start_training()
    for phase in ("forward", "backward", "optimizer"):
        getattr(profiler, f"start_{phase}")()
        assert getattr(profiler, f"stop_{phase}")() == 0
    profiler.record_step(64)
    clock[0] = 4
    assert profiler.stop_training() == 3
    clock[0] = 5
    profile = profiler.stop()
    assert (
        calls == ["sync", "sync"] + ["record"] * 6 + ["sync", "sync"] + ["resolve"] * 3
    )
    assert (profile.steps, profile.tokens, profile.total_seconds) == (1, 64, 5)
    assert profile.training_seconds == 3
    assert (
        profile.forward_seconds,
        profile.backward_seconds,
        profile.optimizer_seconds,
    ) == (0.25,) * 3


def test_profile_snapshot_is_independent_and_reset_clears_all_phases(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: clock[0])
    profiler = TrainingProfiler("cpu")
    phases = (
        "training",
        "data",
        "device_transfer",
        "forward",
        "backward",
        "optimizer",
        "evaluation",
        "hellaswag",
        "checkpoint",
    )
    # Inactive hooks must not collect work.
    for phase in phases:
        getattr(profiler, f"start_{phase}")()
        assert getattr(profiler, f"stop_{phase}")() == 0
    profiler.record_step(-1)
    for _ in range(2):
        profiler.start()
        for phase in phases:
            getattr(profiler, f"start_{phase}")()
            clock[0] += 1
            assert getattr(profiler, f"stop_{phase}")() == 1
        profiler.record_step(32)
        profile = profiler.stop()
        assert profile.total_seconds == 9
    total = profiler.final_profile()
    expected = dict.fromkeys(asdict(total), 2.0)
    expected.update(steps=2, tokens=64, total_seconds=18.0, evaluation_seconds=4.0)
    assert asdict(total) == expected
    total.tokens = -100
    profile.training_seconds = -100
    assert profiler.final_profile().tokens == 64
    assert profiler.final_profile().training_seconds == 2
    profiler.reset()
    assert asdict(profiler.final_profile()) == asdict(TrainingProfile())
    profiler.start()
    assert profiler.stop().total_seconds == 0


def test_performance_and_completion_keep_the_same_timing_schema(tmp_path, monkeypatch):
    profile = TrainingProfile(
        steps=2,
        tokens=64,
        total_seconds=10,
        training_seconds=6,
        data_seconds=1,
        device_transfer_seconds=0.5,
        forward_seconds=2,
        backward_seconds=2.5,
        optimizer_seconds=0.25,
        evaluation_seconds=3,
        checkpoint_seconds=1,
        hellaswag_seconds=2,
    )
    context = cast(
        TrainingContext,
        SimpleNamespace(
            step=9,
            tokens_seen=288,
            state=SimpleNamespace(
                optimizer_updates=8,
                skipped_updates=1,
                update_accounting_source="recorded",
            ),
            profiler=SimpleNamespace(final_profile=lambda: profile),
        ),
    )
    logger = TrainingLogger(tmp_path, profile_performance=True)
    monkeypatch.setattr(logger, "_timestamp", lambda: "fixed")
    monkeypatch.setattr(logger, "_elapsed_seconds", lambda: 10)
    try:
        logger.performance_window(
            context=context,
            final=True,
            metrics=ThroughputMetrics(2, 64, 8),
            profile=profile,
            peak_memory_allocated_gib=1,
            peak_memory_reserved_gib=2,
        )
        logger.complete(context=context)
        logger.complete(context=context)
    finally:
        logger.close()
    events = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [event["event"] for event in events] == ["performance", "run_complete"]
    expected_timings = {
        "total_seconds": 10,
        "training_seconds": 6,
        "data_seconds": 1,
        "device_transfer_seconds": 0.5,
        "forward_seconds": 2,
        "backward_seconds": 2.5,
        "optimizer_seconds": 0.25,
        "evaluation_seconds": 3,
        "loss_evaluation_seconds": 1,
        "hellaswag_seconds": 2,
        "checkpoint_seconds": 1,
    }
    for event in events:
        assert {key: event[key] for key in expected_timings} == expected_timings
        assert list(event)[-11:] == list(expected_timings)
        assert event["profiled_steps"] == 2
        assert event["profiled_tokens"] == 64
    assert events[0]["tokens_per_second"] == 8
    assert events[0]["end_to_end_tokens_per_second"] == 6.4
    assert events[1]["training_tokens_per_second"] == 64 / 6
    assert events[1]["skipped_updates"] == 1


@pytest.mark.parametrize("complete", [False, True])
def test_interactive_redraw_and_close_preserve_completion(tmp_path, capsys, complete):
    logger = TrainingLogger(tmp_path)
    logger._interactive_terminal = True
    logger._draw_dashboard(["first", "second", "third"])
    capsys.readouterr()
    logger._draw_dashboard(["new"])
    assert (
        capsys.readouterr().out
        == "\x1b[3A\r\x1b[2K\r\n\x1b[2K\r\n\x1b[2K\r\x1b[2A\r\x1b[2Knew\n"
    )
    if complete:
        context = cast(
            TrainingContext,
            SimpleNamespace(
                step=1,
                tokens_seen=32,
                state=SimpleNamespace(
                    optimizer_updates=1,
                    skipped_updates=0,
                    update_accounting_source="recorded",
                ),
            ),
        )
        logger.complete(context=context)
        assert "TRAINING COMPLETE" in capsys.readouterr().out
    logger.close()
    assert capsys.readouterr().out == ("" if complete else "\x1b[1A\r\x1b[2K\r\n")


def test_async_loss_copy_never_reads_or_overwrites_pending_buffer(
    tmp_path, monkeypatch
):
    """CPU simulation of the nonblocking copy protocol, not CUDA verification."""
    from decoderlab.training import logger as module

    calls = []

    class Tensor:
        is_cuda = True
        device = "cuda:1"

        def detach(self):
            return self

    class Buffer:
        def item(self):
            calls.append("item")
            return 2.5

        def copy_(self, tensor, *, non_blocking):
            assert non_blocking
            calls.append("copy")

    class Event:
        ready = False

        def query(self):
            calls.append("query")
            return self.ready

        def record(self, stream):
            assert stream == "current"
            calls.append("record")

    buffer, event = Buffer(), Event()
    monkeypatch.setattr(module.torch, "Tensor", Tensor)

    def allocate(shape, *, dtype, device, pin_memory):
        assert shape == () and device == "cpu" and pin_memory
        assert dtype == module.torch.float32
        calls.append("allocate")
        return buffer

    monkeypatch.setattr(module.torch, "empty", allocate)
    monkeypatch.setattr(module.torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(module.torch.cuda, "current_stream", lambda device: "current")
    logger = TrainingLogger(tmp_path)
    simulated_loss = cast(module.torch.Tensor, Tensor())
    try:
        logger._update_loss_async(simulated_loss)
        logger._update_loss_async(simulated_loss)
        logger._poll_loss_copy()
        assert logger._latest_loss is None
        assert calls == ["allocate", "copy", "record", "query", "query"]
        event.ready = True
        logger._update_loss_async(simulated_loss)
        assert logger._latest_loss == 2.5
        assert calls[-4:] == ["query", "item", "copy", "record"]
        # A plain loss updates immediately without waiting on the pending event.
        logger._update_loss_async(3.0)
        assert logger._latest_loss == 3.0
        assert calls.count("allocate") == 1
    finally:
        logger.close()


def test_hellaswag_timing_is_an_evaluation_subset_and_accumulates(monkeypatch):
    from decoderlab.observability import metrics

    clock = [0.0]
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: clock[0])
    profiler = TrainingProfiler("cpu")
    profiler.start()
    clock[0] = 1
    profiler.start_evaluation()
    clock[0] = 3
    profiler.stop_evaluation()
    clock[0] = 4
    profiler.start_hellaswag()
    clock[0] = 9
    profiler.stop_hellaswag()
    clock[0] = 12
    profile = profiler.stop()
    assert profile.evaluation_seconds == 7
    assert profile.hellaswag_seconds == 5
    assert profile.loss_evaluation_seconds == 2
    profiler.start()
    assert profiler._hellaswag_timer.elapsed == 0
    clock[0] = 20
    profiler.start_hellaswag()
    clock[0] = 23
    profiler.stop_hellaswag()
    clock[0] = 24
    profiler.stop()
    total = profiler.final_profile()
    assert total.evaluation_seconds == 10
    assert total.hellaswag_seconds == 8
    assert total.loss_evaluation_seconds == 2
    profiler.reset()
    assert profiler.final_profile().hellaswag_seconds == 0


def test_disabled_profiler_does_not_collect_benchmark_time():
    profiler = TrainingProfiler("cpu")
    profiler.start_hellaswag()
    assert profiler.stop_hellaswag() == 0
    assert not profiler._evaluation_timer.running
    assert not profiler._hellaswag_timer.running
