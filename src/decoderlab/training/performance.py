"""Training performance tracking."""

from __future__ import annotations

import time

from decoderlab.observability.metrics import (
    get_peak_memory_stats_gib,
    reset_peak_memory_stats,
)
from decoderlab.training.logger import NullTrainingLogger, TrainingLogger

from .context import TrainingContext


class LiveThroughput:
    """Estimate throughput without synchronizing CUDA."""

    def __init__(
        self,
        warmup_tokens: int,
        tokens_seen: int,
    ) -> None:
        self.warmup_tokens = warmup_tokens
        self._started_at: float | None = None
        self._tokens = 0

        if tokens_seen >= warmup_tokens:
            self._started_at = time.monotonic()

    def record_step(
        self,
        tokens: int,
        tokens_seen: int,
    ) -> float | None:
        """Record completed tokens and return current wall throughput."""

        if self._started_at is None:
            if tokens_seen < self.warmup_tokens:
                return None

            self._started_at = time.monotonic()
            return None

        self._tokens += tokens
        elapsed = time.monotonic() - self._started_at
        if elapsed <= 0.0:
            return None

        return self._tokens / elapsed


class PerformanceTracker:
    """Track throughput and profiling windows."""

    def __init__(
        self,
        context: TrainingContext,
        logger: TrainingLogger | NullTrainingLogger,
    ) -> None:
        self.context = context
        self.config = context.train_config
        self.logger = logger
        self.warmup_tokens_target = (
            context.tokens_seen + self.config.throughput_warmup_tokens
        )

        self.ready = self.config.throughput_warmup_tokens == 0

        self.next_report_tokens = (
            self.warmup_tokens_target + self.config.throughput_interval_tokens
        )

    def start_window(self) -> None:
        """Start a performance measurement window."""

        reset_peak_memory_stats(self.context.device)

        self.context.throughput.start()
        self.context.profiler.start()

    def maybe_start_after_warmup(self) -> None:
        """Start measurement once warmup is complete."""

        if self.ready:
            return

        if self.context.tokens_seen < self.warmup_tokens_target:
            return

        self.start_window()

        self.ready = True

        self.next_report_tokens = (
            self.context.tokens_seen + self.config.throughput_interval_tokens
        )

        self.logger.performance_warmup_complete(context=self.context)

    def record_step(
        self,
        tokens: int,
    ) -> None:
        """Record one training step."""

        if self.context.throughput.running:
            self.context.throughput.update(tokens)

        if self.context.profiler.running:
            self.context.profiler.record_step(tokens)

    def should_report(self) -> bool:
        """Return whether the current window is complete."""

        return (
            self.context.throughput.running
            and self.context.tokens_seen >= self.next_report_tokens
        )

    def report(
        self,
        final: bool = False,
    ) -> None:
        """Report the current performance window."""

        metrics = self.context.throughput.stop()

        profile = self.context.profiler.stop()

        peak_memory_allocated, peak_memory_reserved = get_peak_memory_stats_gib(
            self.context.device
        )

        self.logger.performance_window(
            context=self.context,
            final=final,
            metrics=metrics,
            profile=profile,
            peak_memory_allocated_gib=peak_memory_allocated,
            peak_memory_reserved_gib=peak_memory_reserved,
        )

        if final:
            return

        self.start_window()

        self.next_report_tokens = (
            self.context.tokens_seen + self.config.throughput_interval_tokens
        )

    def finish(self) -> None:
        """Finish the final performance window."""

        if not self.context.throughput.running:
            return

        self.report(final=True)
