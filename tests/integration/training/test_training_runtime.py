from types import SimpleNamespace
from typing import cast

import pytest
import torch

from decoderlab.config import GPTConfig, TrainConfig
from decoderlab.observability.metrics import (
    ThroughputTracker,
    Timer,
    TrainingProfiler,
    get_peak_memory_stats_gib,
)
from decoderlab.runtime.distributed import DistributedContext, get_local_device
from decoderlab.training.context import TrainingContext
from decoderlab.training.factory import get_global_tokens_per_step
from decoderlab.training.performance import LiveThroughput
from decoderlab.training.step import training_step


def test_global_tokens_per_step_includes_world_size():
    train_config = TrainConfig(
        batch_size=8,
        gradient_accumulation_steps=2,
    )
    gpt_config = GPTConfig(
        vocab_size=32,
        block_size=128,
        n_embd=32,
        n_head=4,
        n_layer=2,
    )
    distributed = DistributedContext(
        enabled=True,
        rank=0,
        local_rank=0,
        world_size=2,
    )

    assert (
        get_global_tokens_per_step(
            train_config,
            gpt_config,
            distributed,
        )
        == 8 * 2 * 128 * 2
    )


def test_cuda_metrics_recognize_indexed_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert ThroughputTracker("cuda:1").cuda
    assert Timer("cuda:1").cuda

    profiler = TrainingProfiler("cuda:1")
    assert profiler._forward_timer.__class__.__name__ == "CudaTimer"


def test_cpu_ddp_mode_uses_cpu_even_when_cuda_exists(monkeypatch):
    monkeypatch.setenv("DECODERLAB_DDP_CPU", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert get_local_device() == "cpu"


def test_peak_memory_stats_report_allocated_and_reserved_gib(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "max_memory_allocated",
        lambda device: 3 * 1024**3,
    )
    monkeypatch.setattr(
        torch.cuda,
        "max_memory_reserved",
        lambda device: 8 * 1024**3,
    )

    assert get_peak_memory_stats_gib("cuda:0") == (3.0, 8.0)


def test_peak_memory_stats_are_zero_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert get_peak_memory_stats_gib("cuda:0") == (0.0, 0.0)


def test_profiler_tracks_batch_assembly_and_transfer_separately(monkeypatch):
    from decoderlab.observability import metrics

    timestamps = iter((0.0, 1.0, 2.0, 3.5, 4.0, 6.0, 7.0, 8.0))
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: next(timestamps))
    profiler = TrainingProfiler("cpu")
    profiler.start()
    profiler.start_training()
    profiler.start_data()
    profiler.stop_data()
    profiler.start_device_transfer()
    profiler.stop_device_transfer()
    profiler.stop_training()

    profile = profiler.stop()
    final_profile = profiler.final_profile()

    assert profile.data_seconds == 1.5
    assert profile.device_transfer_seconds == 2.0
    assert profile.training_seconds == 6.0
    assert profile.total_seconds == 8.0
    assert final_profile.device_transfer_seconds == profile.device_transfer_seconds


def test_live_throughput_starts_after_warmup_without_cuda_sync(monkeypatch):
    import decoderlab.training.performance as performance_module

    now = iter((10.0, 12.0))
    monkeypatch.setattr(
        performance_module.time,
        "monotonic",
        lambda: next(now),
    )
    tracker = LiveThroughput(
        warmup_tokens=100,
        tokens_seen=0,
    )

    assert tracker.record_step(100, 100) is None
    assert tracker.record_step(200, 300) == 100.0


@pytest.mark.parametrize("prefetch_enabled", [False, True])
@pytest.mark.parametrize("precision", ["auto", "fp32", "fp16", "bf16"])
@pytest.mark.parametrize("profiling", [False, True])
def test_training_step_skips_profiler_when_disabled_and_returns_tensor(
    prefetch_enabled, precision, profiling, monkeypatch
):
    from unittest.mock import Mock

    expected_value = 2.0 if prefetch_enabled else 1.0
    if precision in {"fp16", "bf16"}:
        # Production resolution rejects half precision on CPU (tested in runtime
        # settings). Mock that hardware boundary to check the step forwards a
        # resolved dtype into real CPU autocast; this is not a CUDA execution test.
        requested = precision

        def resolved_dtype(device, *, precision):
            assert device == "cpu"
            assert precision == requested
            return torch.float16 if precision == "fp16" else torch.bfloat16

        monkeypatch.setattr("decoderlab.training.step.get_amp_dtype", resolved_dtype)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, xb, yb, *, return_logits):
            assert return_logits is False
            enabled = precision in {"fp16", "bf16"}
            assert torch.is_autocast_enabled("cpu") == enabled
            if enabled:
                assert torch.get_autocast_dtype("cpu") == (
                    torch.float16 if precision == "fp16" else torch.bfloat16
                )
            assert xb.item() == expected_value
            return None, self.weight.square() * xb.mean()

    class Dataset:
        def __init__(self, value):
            self.value, self.calls = value, 0

        def get_batch_on_cpu(self, batch_size):
            self.calls += 1
            return torch.full((1,), self.value), torch.zeros(1)

    class Scaler:
        def scale(self, loss):
            return loss

        def unscale_(self, actual_optimizer):
            assert actual_optimizer is optimizer

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            pass

    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    base, prefetched = Dataset(1.0), Dataset(2.0)
    context = cast(
        TrainingContext,
        SimpleNamespace(
            model=model,
            optimizer=optimizer,
            scaler=Scaler(),
            train_ds=base,
            batch_prefetch=prefetched if prefetch_enabled else None,
            train_config=SimpleNamespace(
                profile_performance=profiling,
                precision=precision,
                gradient_clip_norm=1.0,
                gradient_accumulation_steps=2,
                batch_size=1,
            ),
            device="cpu",
            profiler=Mock(),
            lr_scheduler=SimpleNamespace(
                step=lambda: None,
            ),
        ),
    )

    loss = training_step(context)

    assert isinstance(loss, torch.Tensor)
    assert not loss.requires_grad
    assert loss.item() == expected_value
    assert (base.calls, prefetched.calls) == ((0, 2) if prefetch_enabled else (2, 0))
    calls = [call[0] for call in cast(Mock, context.profiler).mock_calls]
    phase = [
        "start_data",
        "stop_data",
        "start_device_transfer",
        "stop_device_transfer",
        "start_forward",
        "stop_forward",
        "start_backward",
        "stop_backward",
    ]
    assert calls == (
        ["start_training"]
        + phase * 2
        + ["start_optimizer", "stop_optimizer", "stop_training"]
        if profiling
        else []
    )


def test_profiler_accumulates_across_windows():
    profiler = TrainingProfiler("cpu")
    for _ in range(2):
        profiler.start()
        profiler.record_step(64)
        profiler.stop()
    final = profiler.final_profile()
    assert final.steps == 2
    assert final.tokens == 128


def test_training_step_preserves_device_resident_batches_and_loss(monkeypatch):
    """Real meta transfers/backward check placement only, not GPU computation."""
    from contextlib import nullcontext
    from unittest.mock import Mock

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones((), device="meta"))

        def forward(self, inputs, targets, **kwargs):
            assert inputs.device.type == targets.device.type == "meta"
            return None, self.weight.square() * inputs.float().mean()

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    context = SimpleNamespace(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cpu", enabled=False),
        train_ds=SimpleNamespace(
            get_batch_on_cpu=lambda n: (torch.ones(n, 2), torch.zeros(n, 2))
        ),
        device="meta",
        lr_scheduler=Mock(),
        train_config=SimpleNamespace(
            profile_performance=False,
            precision="fp32",
            gradient_accumulation_steps=2,
            batch_size=2,
            gradient_clip_norm=0,
        ),
    )
    monkeypatch.setattr(torch, "autocast", lambda **kwargs: nullcontext())
    loss = training_step(cast(TrainingContext, context))
    assert loss.device.type == "meta" and loss.shape == ()
    context.lr_scheduler.step.assert_called_once()


def test_cuda_graph_marker_delimits_one_optimizer_iteration(monkeypatch):
    """CUDA call routing only; all arithmetic and optimizer state stay on CPU."""
    from contextlib import nullcontext
    from unittest.mock import Mock

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, inputs, targets, **kwargs):
            return None, self.weight.square() * inputs.mean()

    transfer = Mock(side_effect=lambda device: torch.ones(2))
    model = Model()
    context = SimpleNamespace(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        scaler=torch.amp.GradScaler("cpu", enabled=False),
        train_ds=SimpleNamespace(
            get_batch_on_cpu=lambda n: (
                SimpleNamespace(to=transfer),
                SimpleNamespace(to=transfer),
            )
        ),
        device="cuda:0",
        lr_scheduler=Mock(),
        train_config=SimpleNamespace(
            profile_performance=False,
            precision="fp32",
            gradient_accumulation_steps=2,
            batch_size=2,
            gradient_clip_norm=0,
        ),
    )
    zeros = torch.zeros

    def allocate(*args, **kwargs):
        assert kwargs["device"] == "cuda:0"
        return zeros(*args, **{**kwargs, "device": "cpu"})

    marker = Mock()
    monkeypatch.setattr(torch, "zeros", allocate)
    monkeypatch.setattr(torch, "autocast", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", marker)
    assert torch.isfinite(training_step(cast(TrainingContext, context)))
    marker.assert_called_once()
    assert transfer.call_count == 4
    assert all(call.args == ("cuda:0",) for call in transfer.call_args_list)


def _single_cuda_context(tmp_path, precision):
    import numpy as np

    from decoderlab.data.datasets import TextDataset
    from decoderlab.tokenizer import CharTokenizer
    from decoderlab.training.context import TrainingState
    from decoderlab.training.factory import build_lr_scheduler, build_model

    config = TrainConfig(
        device="cuda",
        precision=precision,
        batch_size=2,
        gradient_accumulation_steps=2,
        train_tokens=64,
        profile_performance=False,
        gradient_clip_norm=1,
    )
    config.lr_scheduler.warmup_tokens = 0
    model_config = GPTConfig(4, 8, 16, 2, 1, 0.0)
    model = build_model(model_config, "cuda:0")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    train = TextDataset([np.arange(160) % 4], 8)
    val = TextDataset([np.arange(80) % 4], 8)
    return TrainingContext(
        model=model,
        raw_model=model,
        optimizer=optimizer,
        lr_scheduler=build_lr_scheduler(optimizer, config, 32),
        scaler=torch.amp.GradScaler(
            "cuda", enabled=precision == "fp16", init_scale=128
        ),
        tokenizer=CharTokenizer(list("abcd")),
        gpt_config=model_config,
        train_config=config,
        train_ds=train,
        val_ds=val,
        device="cuda:0",
        out_dir=tmp_path,
        distributed=DistributedContext(False, 0, 0, 1),
        state=TrainingState(0, 0, float("inf")),
        throughput=ThroughputTracker("cuda:0"),
        profiler=TrainingProfiler("cuda:0"),
    )


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_single_cuda_train_validate_checkpoint_cycle(tmp_path, precision):
    from decoderlab.checkpoints.loading import load_checkpoint
    from decoderlab.evaluation.validation import estimate_loss
    from decoderlab.training.checkpoint import save_training_checkpoint
    from decoderlab.training.context import parse_resume_state, restore_rng_state
    from decoderlab.training.logger import NullTrainingLogger

    torch.manual_seed(29)
    context = _single_cuda_context(tmp_path, precision)
    previous = [p.detach().clone() for p in context.raw_model.parameters()]
    loss = training_step(context)
    assert loss.device == torch.device("cuda:0") and torch.isfinite(loss)
    assert context.last_update_applied is True
    assert any(
        not torch.equal(p, old)
        for p, old in zip(context.raw_model.parameters(), previous, strict=True)
    )
    assert all(
        p.device == torch.device("cuda:0") for p in context.raw_model.parameters()
    )
    context.advance_step()
    scores = estimate_loss(
        context.raw_model,
        context.train_ds,
        context.val_ds,
        2,
        2,
        "cuda:0",
        precision=precision,
    )
    assert all(torch.isfinite(torch.tensor(value)) for value in scores.values())
    save_training_checkpoint(context, NullTrainingLogger())
    state = load_checkpoint(tmp_path, "cpu")[3]
    assert all(t.device.type == "cpu" for t in state["model"].values())
    expected = torch.rand(12, device="cuda:0")
    torch.rand(19, device="cuda:0")
    restore_rng_state(parse_resume_state(state), device="cuda:0")
    assert torch.equal(torch.rand(12, device="cuda:0"), expected)


@pytest.mark.gpu
def test_compiled_cuda_iterations_keep_outputs_valid(tmp_path):
    _require_compiled_cuda()
    context = _single_cuda_context(tmp_path, "fp32")
    context.model = cast(
        torch.nn.Module,
        torch.compile(context.raw_model, mode="reduce-overhead", fullgraph=True),
    )
    losses = [training_step(context).clone() for _ in range(4)]
    assert all(
        loss.device == torch.device("cuda:0") and torch.isfinite(loss)
        for loss in losses
    )


def _require_compiled_cuda():
    from importlib import import_module
    from importlib.util import find_spec

    from torch.utils._triton import has_triton

    major, minor = torch.cuda.get_device_capability(0)
    if major < 7:
        pytest.skip(
            f"Compiled CUDA requires compute capability >= 7.0; GPU 0 has {major}.{minor}"
        )
    if find_spec("triton") is None:
        pytest.skip(
            "Compiled CUDA requires a compatible Triton installation (including Windows builds)"
        )
    # A missing package is a prerequisite skip; a broken installed import must fail.
    import_module("triton")
    if not has_triton():
        pytest.skip(
            f"Installed PyTorch/Triton backend does not support this GPU ({major}.{minor})"
        )


@pytest.mark.parametrize(
    "capability,installed,backend,reason",
    [
        ((6, 1), True, True, "GPU 0 has 6.1"),
        ((8, 0), False, True, "compatible Triton installation"),
        ((8, 0), True, False, "backend does not support"),
        ((7, 5), True, True, None),
        ((8, 0), "broken", True, "Triton import failure"),
    ],
)
def test_compiled_cuda_prerequisites_use_capabilities_not_os(
    monkeypatch, capability, installed, backend, reason
):
    import importlib
    import importlib.util

    from torch.utils import _triton

    find = importlib.util.find_spec
    load = importlib.import_module
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: (
            (object() if installed else None) if name == "triton" else find(name, *args)
        ),
    )

    def import_backend(name, *args):
        if name == "triton":
            if installed == "broken":
                raise ImportError("Triton import failure")
            return SimpleNamespace()
        return load(name, *args)

    monkeypatch.setattr(importlib, "import_module", import_backend)
    monkeypatch.setattr(_triton, "has_triton", lambda: backend)
    if installed == "broken":
        with pytest.raises(ImportError, match=reason):
            _require_compiled_cuda()
    elif reason:
        with pytest.raises(pytest.skip.Exception, match=reason):
            _require_compiled_cuda()
    else:
        _require_compiled_cuda()


def test_compiled_cuda_errors_are_not_converted_to_skips(tmp_path, monkeypatch):
    import sys

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_require_compiled_cuda", lambda: None)
    monkeypatch.setattr(
        module, "_single_cuda_context", lambda *_: SimpleNamespace(raw_model=object())
    )

    def broken_compile(*args, **kwargs):
        raise RuntimeError("compiler regression")

    monkeypatch.setattr(torch, "compile", broken_compile)
    with pytest.raises(RuntimeError, match="compiler regression"):
        test_compiled_cuda_iterations_keep_outputs_valid(tmp_path)


@pytest.mark.parametrize("distributed", [False, True])
def test_accumulation_matches_one_effective_batch_and_steps_once(
    monkeypatch, distributed
):
    """A known gradient below clipping threshold exposes missing loss scaling."""
    from contextlib import contextmanager
    from unittest.mock import Mock

    class RecordingDDP(torch.nn.Module):
        """Observe synchronization scope only; no process group or GPU compute."""

        def __init__(self, module):
            super().__init__()
            self.module = module
            self.suppressed = False
            self.observed = []
            module.weight.register_hook(
                lambda grad: self.observed.append(("backward", self.suppressed))
            )

        @contextmanager
        def no_sync(self):
            self.suppressed = True
            try:
                yield
            finally:
                self.suppressed = False

        def forward(self, *args, **kwargs):
            self.observed.append(("forward", self.suppressed))
            return self.module(*args, **kwargs)

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", RecordingDDP)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25))
            self.unused = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, xb, yb, return_logits=False):
            return None, torch.nn.functional.mse_loss(xb * self.weight, yb)

    class Dataset:
        def __init__(self):
            self.position = 0

        def get_batch_on_cpu(self, batch_size):
            x, y = torch.tensor([[1.0], [2.0]]), torch.tensor([[0.5], [0.25]])
            start = self.position
            self.position += batch_size
            return x[start : self.position], y[start : self.position]

    weights = []
    for microbatch, accumulation in [(2, 1), (1, 2)]:
        model = Model()
        raw = model
        optimizer = torch.optim.SGD([model.weight], lr=0.1)
        optimizer.add_param_group({"params": [model.unused], "weight_decay": 1.0})
        model.unused.grad = torch.ones_like(model.unused)
        if distributed:
            model = RecordingDDP(model)
        step = Mock(wraps=optimizer.step)
        optimizer.step = step
        schedule = Mock()
        context = cast(
            TrainingContext,
            SimpleNamespace(
                model=model,
                optimizer=optimizer,
                scaler=torch.amp.GradScaler("cpu", enabled=False),
                train_ds=Dataset(),
                train_config=SimpleNamespace(
                    profile_performance=False,
                    precision="auto",
                    gradient_clip_norm=1.0,
                    batch_size=microbatch,
                    gradient_accumulation_steps=accumulation,
                ),
                device="cpu",
                lr_scheduler=SimpleNamespace(step=schedule),
            ),
        )
        loss = training_step(context)
        torch.testing.assert_close(loss, torch.tensor(0.0625))
        torch.testing.assert_close(raw.weight.detach(), torch.tensor(0.225))
        assert raw.unused.grad is None
        torch.testing.assert_close(raw.unused.detach(), torch.tensor(1.0))
        step.assert_called_once()
        schedule.assert_called_once()
        assert context.last_update_applied is True
        if distributed:
            expected = [
                (phase, index < accumulation - 1)
                for index in range(accumulation)
                for phase in ("forward", "backward")
            ]
            assert model.observed == expected
        weights.append(raw.weight.detach())
    torch.testing.assert_close(weights[0], weights[1])
