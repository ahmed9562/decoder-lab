"""Training performance metrics and profiling."""

from __future__ import annotations

import time
from dataclasses import dataclass, fields, replace

import torch

# Throughput


@dataclass
class ThroughputMetrics:
    """Aggregated throughput statistics."""

    steps: int = 0
    tokens: int = 0
    elapsed_seconds: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        """Return average throughput in tokens per second."""

        if self.elapsed_seconds <= 0.0:
            return 0.0

        return self.tokens / self.elapsed_seconds

    @property
    def tokens_per_hour(self) -> float:
        """Return average throughput in tokens per hour."""

        return self.tokens_per_second * 3600.0


class ThroughputTracker:
    """Measure training throughput over a controlled window.

    CUDA synchronization is performed only at the beginning
    and end of the measurement window.
    """

    def __init__(
        self,
        device: str,
    ) -> None:
        self.device = device

        self._started = False
        self._start_time = 0.0

        self._steps = 0
        self._tokens = 0

    @property
    def running(self) -> bool:
        """Whether a measurement window is active."""

        return self._started

    @property
    def cuda(self) -> bool:
        """Whether CUDA is available for this tracker."""

        return self.device.startswith("cuda") and torch.cuda.is_available()

    def start(self) -> None:
        """Start a new measurement window."""

        if self._started:
            raise RuntimeError("Throughput tracker is already running.")

        if self.cuda:
            torch.cuda.synchronize()

        self._start_time = time.perf_counter()
        self._steps = 0
        self._tokens = 0
        self._started = True

    def update(
        self,
        tokens: int,
    ) -> None:
        """Record one consumed training attempt."""

        if not self._started:
            raise RuntimeError("Throughput tracker must be started before update().")

        if tokens <= 0:
            raise ValueError(f"tokens must be > 0, got {tokens}")

        self._steps += 1
        self._tokens += tokens

    def stop(self) -> ThroughputMetrics:
        """Stop measurement and return aggregated metrics."""

        if not self._started:
            raise RuntimeError("Throughput tracker is not running.")

        if self.cuda:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - self._start_time

        self._started = False

        return ThroughputMetrics(
            steps=self._steps,
            tokens=self._tokens,
            elapsed_seconds=elapsed,
        )


# Wall-clock timer


class Timer:
    """Simple wall-clock timer.

    CUDA synchronization is optional.

    Use synchronize_cuda=True only for timers where a complete
    CUDA boundary is intentional, such as an end-to-end
    measurement window.

    For normal CPU timing, leave it False.
    """

    def __init__(
        self,
        device: str,
        synchronize_cuda: bool = False,
    ) -> None:
        self.device = device
        self.synchronize_cuda = synchronize_cuda

        self._start_time = 0.0
        self._elapsed = 0.0
        self._running = False

    @property
    def cuda(self) -> bool:
        """Whether CUDA synchronization is available."""

        return self.device.startswith("cuda") and torch.cuda.is_available()

    @property
    def running(self) -> bool:
        """Whether the timer is currently running."""

        return self._running

    @property
    def elapsed(self) -> float:
        """Return accumulated elapsed seconds."""

        return self._elapsed

    def start(self) -> None:
        """Start the timer."""

        if self._running:
            raise RuntimeError("Timer is already running.")

        if self.synchronize_cuda and self.cuda:
            torch.cuda.synchronize()

        self._start_time = time.perf_counter()
        self._running = True

    def stop(self) -> float:
        """Stop the timer and return elapsed seconds."""

        if not self._running:
            raise RuntimeError("Timer is not running.")

        if self.synchronize_cuda and self.cuda:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - self._start_time

        self._elapsed += elapsed
        self._running = False

        return elapsed

    def reset(self) -> None:
        """Reset accumulated timing."""

        self._start_time = 0.0
        self._elapsed = 0.0
        self._running = False


# CUDA event timer


class CudaTimer:
    """Measure GPU execution using CUDA events.

    start() and stop() only record CUDA events.

    They do NOT call torch.cuda.synchronize().

    The events are resolved later, after the profiling window
    has synchronized CUDA.
    """

    def __init__(self) -> None:
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        self._start_event: torch.cuda.Event | None = None

        self._elapsed = 0.0
        self._running = False

    @property
    def running(self) -> bool:
        """Whether the timer is currently running."""

        return self._running

    @property
    def elapsed(self) -> float:
        """Return accumulated elapsed seconds."""

        return self._elapsed

    def start(self) -> None:
        """Record the beginning of GPU work."""

        if self._running:
            raise RuntimeError("CUDA timer is already running.")

        self._start_event = torch.cuda.Event(enable_timing=True)

        self._start_event.record()

        self._running = True

    def stop(self) -> None:
        """Record the end of GPU work.

        This does not synchronize CUDA.
        """

        if not self._running:
            raise RuntimeError("CUDA timer is not running.")

        if self._start_event is None:
            raise RuntimeError("CUDA timer has no start event.")

        end_event = torch.cuda.Event(enable_timing=True)

        end_event.record()

        self._events.append(
            (
                self._start_event,
                end_event,
            )
        )

        self._start_event = None
        self._running = False

    def resolve(self) -> float:
        """Resolve all recorded CUDA events.

        This method must only be called after CUDA has been
        synchronized.

        Returns:
            Total elapsed GPU time in seconds for all recorded
            event pairs since the previous resolve/reset.
        """

        if not self._events:
            return 0.0

        elapsed_seconds = (
            sum(
                start_event.elapsed_time(end_event)
                for start_event, end_event in self._events
            )
            / 1000.0
        )

        self._elapsed += elapsed_seconds

        self._events.clear()

        return elapsed_seconds

    def reset(self) -> None:
        """Reset accumulated timing and recorded events."""

        self._events.clear()
        self._start_event = None

        self._elapsed = 0.0
        self._running = False


# End-to-end training profiler


@dataclass
class TrainingProfile:
    """Performance statistics for an end-to-end training window."""

    steps: int = 0
    tokens: int = 0

    total_seconds: float = 0.0
    training_seconds: float = 0.0
    data_seconds: float = 0.0
    device_transfer_seconds: float = 0.0
    forward_seconds: float = 0.0
    backward_seconds: float = 0.0
    optimizer_seconds: float = 0.0
    evaluation_seconds: float = 0.0
    checkpoint_seconds: float = 0.0
    # Included in evaluation_seconds, not an additional top-level phase.
    hellaswag_seconds: float = 0.0

    @property
    def loss_evaluation_seconds(self) -> float:
        return max(0.0, self.evaluation_seconds - self.hellaswag_seconds)

    @property
    def tokens_per_second(self) -> float:
        """End-to-end throughput."""

        if self.total_seconds <= 0.0:
            return 0.0

        return self.tokens / self.total_seconds

    @property
    def tokens_per_hour(self) -> float:
        """End-to-end throughput in tokens per hour."""

        return self.tokens_per_second * 3600.0

    @property
    def training_tokens_per_second(self) -> float:
        """Training-step throughput, including batch acquisition."""

        if self.training_seconds <= 0.0:
            return 0.0

        return self.tokens / self.training_seconds

    @property
    def training_tokens_per_hour(self) -> float:
        """Training-only throughput in tokens per hour."""

        return self.training_tokens_per_second * 3600.0

    def timings(self) -> dict[str, float]:
        """Stable JSONL timing fields; nested phases are not additive."""
        return {
            "total_seconds": self.total_seconds,
            "training_seconds": self.training_seconds,
            "data_seconds": self.data_seconds,
            "device_transfer_seconds": self.device_transfer_seconds,
            "forward_seconds": self.forward_seconds,
            "backward_seconds": self.backward_seconds,
            "optimizer_seconds": self.optimizer_seconds,
            "evaluation_seconds": self.evaluation_seconds,
            "loss_evaluation_seconds": self.loss_evaluation_seconds,
            "hellaswag_seconds": self.hellaswag_seconds,
            "checkpoint_seconds": self.checkpoint_seconds,
        }


class TrainingProfiler:
    """Account for consumed attempts and nested phase timings.

    Total-window and per-attempt training boundaries synchronize CUDA.
    Forward/backward/optimizer use CUDA events, resolved after the total
    boundary. Data/transfer are inside training; HellaSwag is inside evaluation.
    """

    def __init__(self, device: str) -> None:
        self.device = device
        self._total_timer = Timer(device, synchronize_cuda=True)
        self._training_timer = Timer(device, synchronize_cuda=True)
        self._data_timer = Timer(device)
        self._device_transfer_timer = Timer(device)
        self._evaluation_timer = Timer(device)
        self._hellaswag_timer = Timer(device)
        self._checkpoint_timer = Timer(device)
        cuda = device.startswith("cuda") and torch.cuda.is_available()
        self._forward_timer = CudaTimer() if cuda else Timer(device)
        self._backward_timer = CudaTimer() if cuda else Timer(device)
        self._optimizer_timer = CudaTimer() if cuda else Timer(device)
        self._phase_timers = {
            "training_seconds": self._training_timer,
            "data_seconds": self._data_timer,
            "device_transfer_seconds": self._device_transfer_timer,
            "evaluation_seconds": self._evaluation_timer,
            "hellaswag_seconds": self._hellaswag_timer,
            "checkpoint_seconds": self._checkpoint_timer,
            "forward_seconds": self._forward_timer,
            "backward_seconds": self._backward_timer,
            "optimizer_seconds": self._optimizer_timer,
        }
        self._steps = 0
        self._tokens = 0
        self._totals = TrainingProfile()

    @property
    def running(self) -> bool:
        return self._total_timer.running

    def start(self) -> None:
        if self.running:
            raise RuntimeError("Training profiler is already running.")
        self.reset(clear_totals=False)
        self._total_timer.start()

    def record_step(self, tokens: int) -> None:
        """Record one consumed attempt, including a skipped optimizer update."""
        if not self.running:
            return
        if tokens <= 0:
            raise ValueError(f"tokens must be > 0, got {tokens}")
        self._steps += 1
        self._tokens += tokens

    def _start(self, timer: Timer | CudaTimer) -> None:
        if self.running:
            timer.start()

    @staticmethod
    def _stop(timer: Timer | CudaTimer) -> float:
        if not timer.running:
            return 0.0
        if isinstance(timer, CudaTimer):
            timer.stop()
            return 0.0
        return timer.stop()

    def start_data(self) -> None:
        self._start(self._data_timer)

    def stop_data(self) -> float:
        return self._stop(self._data_timer)

    def start_device_transfer(self) -> None:
        self._start(self._device_transfer_timer)

    def stop_device_transfer(self) -> float:
        return self._stop(self._device_transfer_timer)

    def start_forward(self) -> None:
        self._start(self._forward_timer)

    def stop_forward(self) -> float:
        return self._stop(self._forward_timer)

    def start_backward(self) -> None:
        self._start(self._backward_timer)

    def stop_backward(self) -> float:
        return self._stop(self._backward_timer)

    def start_optimizer(self) -> None:
        self._start(self._optimizer_timer)

    def stop_optimizer(self) -> float:
        return self._stop(self._optimizer_timer)

    def start_evaluation(self) -> None:
        self._start(self._evaluation_timer)

    def stop_evaluation(self) -> float:
        return self._stop(self._evaluation_timer)

    def start_checkpoint(self) -> None:
        self._start(self._checkpoint_timer)

    def stop_checkpoint(self) -> float:
        return self._stop(self._checkpoint_timer)

    def start_training(self) -> None:
        self._start(self._training_timer)

    def stop_training(self) -> float:
        return self._stop(self._training_timer)

    def start_hellaswag(self) -> None:
        if not self.running:
            return
        self.start_evaluation()
        self._hellaswag_timer.start()

    def stop_hellaswag(self) -> float:
        if not self._hellaswag_timer.running:
            return 0.0
        elapsed = self._hellaswag_timer.stop()
        self.stop_evaluation()
        return elapsed

    def stop(self) -> TrainingProfile:
        if not self.running:
            raise RuntimeError("Training profiler is not running.")
        # Complete all GPU events before resolving them; no additional sync here.
        total_seconds = self._total_timer.stop()
        for timer in (self._forward_timer, self._backward_timer, self._optimizer_timer):
            if isinstance(timer, CudaTimer):
                timer.resolve()
        profile = TrainingProfile(
            steps=self._steps,
            tokens=self._tokens,
            total_seconds=total_seconds,
            **{name: timer.elapsed for name, timer in self._phase_timers.items()},
        )
        for field in fields(TrainingProfile):
            setattr(
                self._totals,
                field.name,
                getattr(self._totals, field.name) + getattr(profile, field.name),
            )
        return profile

    def final_profile(self) -> TrainingProfile:
        """Return an independent snapshot of completed windows."""
        return replace(self._totals)

    def reset(self, *, clear_totals: bool = True) -> None:
        self._total_timer.reset()
        for timer in self._phase_timers.values():
            timer.reset()
        self._steps = 0
        self._tokens = 0
        if clear_totals:
            self._totals = TrainingProfile()


def reset_peak_memory_stats(
    device: str,
) -> None:
    """Reset CUDA peak-memory statistics."""

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_stats_gib(
    device: str,
) -> tuple[float, float]:
    """Return peak PyTorch allocated and reserved CUDA memory in GiB."""

    if not device.startswith("cuda") or not torch.cuda.is_available():
        return 0.0, 0.0

    allocated_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    reserved_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    return allocated_gib, reserved_gib
