"""Training console and structured JSONL reporting."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import torch

from decoderlab.data.sampling import EpochCoverage
from decoderlab.runtime.precision import get_amp_dtype

from .console import ConsoleRenderer, ProgressSnapshot
from .context import TrainingContext


class TrainingLogger:
    """Human-readable console logging + structured JSONL telemetry.

    Terminal output has two kinds of content:

    1. Permanent output
       - startup information
       - resume information
       - final summary

    2. Ephemeral output
       - the live training dashboard

    On a real interactive terminal, the dashboard is redrawn
    in-place using ANSI cursor control.

    On non-interactive environments such as Google Colab,
    Kaggle notebooks, redirected stdout, etc., ANSI cursor
    movement is avoided. Dashboard updates are printed as
    normal output instead.
    """

    DASHBOARD_WIDTH = ConsoleRenderer.DASHBOARD_WIDTH
    _detect_interactive_terminal = staticmethod(
        ConsoleRenderer._detect_interactive_terminal
    )

    def __init__(
        self,
        run_dir: str | Path,
        *,
        run_id: str | None = None,
        rank: int = 0,
        status_interval_seconds: float = 5.0,
        profile_performance: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id or self.run_dir.name
        self.rank = rank
        self.profile_performance = profile_performance
        self.status_interval_seconds = status_interval_seconds

        self._start_time = time.monotonic()

        self._last_status_time = self._start_time
        self._last_status_step = -1

        self._metrics_file = None
        # Output capabilities

        self._console = ConsoleRenderer(
            rank=rank, interactive=self._detect_interactive_terminal()
        )
        # Latest training status.
        self._latest_loss: float | None = None
        self._latest_tokens_per_second: float | None = None
        self._latest_peak_memory_allocated: float | None = None
        self._latest_peak_memory_reserved: float | None = None

        # Asynchronous loss transfer.
        self._loss_cpu_buffer = None
        self._loss_copy_event = None
        self._loss_copy_pending = False

        # Latest evaluation.
        self._latest_train_loss: float | None = None
        self._latest_val_loss: float | None = None
        self._latest_eval_step: int | None = None
        self._latest_hellaswag: dict | None = None
        self._hellaswag_running_step: int | None = None

        # Latest performance.
        self._latest_performance = None

        # Target token count used by the dashboard.
        self._train_tokens: int | None = None

        # Once complete() has printed the final summary, the
        # dashboard must never be removed by close().
        self._completed = False

        if self.rank == 0:
            self.run_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            metrics_path = self.run_dir / "metrics.jsonl"

            self._metrics_file = open(  # noqa: SIM115 - The logger owns this handle until close().
                metrics_path,
                "a",
                encoding="utf-8",
            )

    # Lifecycle

    def close(self) -> None:
        """Close the metrics file.

        If training completed successfully, the final dashboard
        must remain visible. Therefore close() must NOT attempt
        to erase it after complete().
        """

        if not self._completed:
            self._console._stop_dashboard()

        if self._metrics_file is not None:
            self._metrics_file.close()
            self._metrics_file = None

    # Internal helpers
    def _poll_loss_copy(self) -> None:
        """Consume the loss copy only if the GPU has finished it."""

        if not self._loss_copy_pending:
            return

        if self._loss_copy_event is None or self._loss_cpu_buffer is None:
            return

        if not self._loss_copy_event.query():
            return

        # Safe: the CUDA-to-CPU copy has completed.
        self._latest_loss = self._loss_cpu_buffer.item()
        self._loss_copy_pending = False

    def _update_loss_async(
        self,
        loss: float | torch.Tensor,
    ) -> None:
        """Update loss without blocking for CUDA computation."""

        if not isinstance(loss, torch.Tensor):
            self._latest_loss = loss
            return

        if not loss.is_cuda:
            self._latest_loss = loss.item()
            return

        # Reap a previously completed copy, if available.
        self._poll_loss_copy()

        # Do not overwrite a buffer whose previous copy is
        # still in flight. The next dashboard update can retry.
        if self._loss_copy_pending:
            return

        if self._loss_cpu_buffer is None:
            self._loss_cpu_buffer = torch.empty(
                (),
                dtype=torch.float32,
                device="cpu",
                pin_memory=True,
            )
            self._loss_copy_event = torch.cuda.Event()
        if self._loss_cpu_buffer is None or self._loss_copy_event is None:
            return

        # Enqueue a device-to-host transfer without waiting.
        self._loss_cpu_buffer.copy_(
            loss.detach(),
            non_blocking=True,
        )

        self._loss_copy_event.record(torch.cuda.current_stream(loss.device))

        self._loss_copy_pending = True

    def _timestamp(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _elapsed_seconds(self) -> float:
        return time.monotonic() - self._start_time

    def _write_event(
        self,
        event: str,
        *,
        flush: bool = True,
        **fields: Any,
    ) -> None:
        """Write one structured event to JSONL."""

        if self._metrics_file is None:
            return

        record = {
            "run_id": self.run_id,
            "event": event,
            "timestamp": self._timestamp(),
            "elapsed_seconds": (self._elapsed_seconds()),
            **fields,
        }

        self._metrics_file.write(
            json.dumps(
                record,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )

        if flush:
            self._metrics_file.flush()

    # Terminal dashboard rendering
    # Dashboard construction

    @property
    def _interactive_terminal(self) -> bool:
        return self._console._interactive_terminal

    @_interactive_terminal.setter
    def _interactive_terminal(self, value: bool) -> None:
        self._console._interactive_terminal = value

    def _draw_dashboard(self, lines: list[str]) -> None:
        self._console._draw_dashboard(lines)

    def _build_dashboard(
        self, *, context: TrainingContext, train_tokens: int
    ) -> list[str]:
        return self._console._build_dashboard(
            context=context,
            train_tokens=train_tokens,
            elapsed=self._elapsed_seconds(),
            state=ProgressSnapshot(
                loss=self._latest_loss,
                tokens_per_second=self._latest_tokens_per_second,
                peak_memory_allocated=self._latest_peak_memory_allocated,
                peak_memory_reserved=self._latest_peak_memory_reserved,
                train_loss=self._latest_train_loss,
                val_loss=self._latest_val_loss,
                eval_step=self._latest_eval_step,
                hellaswag=self._latest_hellaswag,
                hellaswag_running_step=self._hellaswag_running_step,
                profile=self._latest_performance,
                profile_performance=self.profile_performance,
            ),
        )

    # Run lifecycle

    def run_start(
        self,
        *,
        context: TrainingContext,
        train_tokens: int,
        tokens_per_step: int,
    ) -> None:
        """Record and display the start of a training run."""

        self._train_tokens = train_tokens

        config = context.train_config
        model = context.raw_model
        tokenizer = context.tokenizer
        gpt_config = context.gpt_config
        scheduler_config = config.lr_scheduler

        amp_dtype = get_amp_dtype(
            context.device, precision=context.train_config.precision
        )

        self._write_event(
            "run_start",
            step=context.step,
            tokens_seen=context.tokens_seen,
            train_tokens=train_tokens,
            tokens_per_step=tokens_per_step,
            device=str(context.device),
            pytorch_version=torch.__version__,
            cuda_available=torch.cuda.is_available(),
            cuda_version=torch.version.cuda,
            gpu_count=torch.cuda.device_count(),
            gpu=(
                torch.cuda.get_device_name(context.device)
                if torch.device(context.device).type == "cuda"
                else None
            ),
            parameters=model.num_parameters(),
            vocabulary_size=tokenizer.vocab_size,
            block_size=gpt_config.block_size,
            embedding_size=gpt_config.n_embd,
            layers=gpt_config.n_layer,
            heads=gpt_config.n_head,
            amp_dtype=(str(amp_dtype) if amp_dtype else None),
            compile_enabled=config.compile,
            profile_performance=config.profile_performance,
            lr_scheduler=scheduler_config.type,
            lr_warmup_tokens=scheduler_config.warmup_tokens,
            lr_minimum=scheduler_config.min_learning_rate,
        )

        self._console._print_training_header(
            context=context,
            train_tokens=train_tokens,
            tokens_per_step=tokens_per_step,
        )

    def resume(
        self,
        *,
        context: TrainingContext,
    ) -> None:
        """Record and display a resumed training run."""

        config = context.train_config
        current_lr = context.optimizer.param_groups[0]["lr"]

        amp_dtype = get_amp_dtype(
            context.device, precision=context.train_config.precision
        )

        self._write_event(
            "resume",
            step=context.step,
            tokens_seen=context.tokens_seen,
            checkpoint=str(context.out_dir),
            best_val_loss=context.best_val_loss,
            learning_rate=current_lr,
            device=str(context.device),
            amp_dtype=(str(amp_dtype) if amp_dtype else None),
            compile_enabled=config.compile,
        )

        self._console._stop_dashboard()

        self._console.print_resume(
            context=context,
            current_lr=current_lr,
            amp_dtype=amp_dtype,
        )

    # Live status

    def maybe_status(
        self,
        *,
        context: TrainingContext,
        train_tokens: int | None = None,
        loss: float | torch.Tensor | None = None,
        tokens_per_second: float | None = None,
        peak_memory_gib: float | None = None,
        peak_memory_reserved_gib: float | None = None,
    ) -> bool:
        """Redraw the live dashboard when the interval has elapsed."""

        now = time.monotonic()

        if now - self._last_status_time < self.status_interval_seconds:
            return False

        if context.step == self._last_status_step:
            return False

        self._last_status_time = now
        self._last_status_step = context.step

        if train_tokens is not None:
            self._train_tokens = train_tokens

        # Pick up a completed transfer without blocking.
        self._poll_loss_copy()

        if loss is not None:
            self._update_loss_async(loss)

        self._render_status(
            context=context,
            train_tokens=train_tokens,
            tokens_per_second=tokens_per_second,
            peak_memory_gib=peak_memory_gib,
            peak_memory_reserved_gib=peak_memory_reserved_gib,
        )

        return True

    def status(
        self,
        *,
        context: TrainingContext,
        train_tokens: int | None = None,
        loss: float | None = None,
        tokens_per_second: float | None = None,
        peak_memory_gib: float | None = None,
        peak_memory_reserved_gib: float | None = None,
    ) -> None:
        """Force a live dashboard redraw."""

        if train_tokens is not None:
            self._train_tokens = train_tokens

        if loss is not None:
            self._latest_loss = loss

        self._render_status(
            context=context,
            train_tokens=train_tokens,
            tokens_per_second=tokens_per_second,
            peak_memory_gib=peak_memory_gib,
            peak_memory_reserved_gib=peak_memory_reserved_gib,
        )

    def _render_status(
        self,
        *,
        context: TrainingContext,
        train_tokens: int | None,
        tokens_per_second: float | None,
        peak_memory_gib: float | None,
        peak_memory_reserved_gib: float | None,
    ) -> None:
        """Apply shared display values after the caller has updated loss."""
        if tokens_per_second is not None:
            self._latest_tokens_per_second = tokens_per_second

        if peak_memory_gib is not None:
            self._latest_peak_memory_allocated = peak_memory_gib

        if peak_memory_reserved_gib is not None:
            self._latest_peak_memory_reserved = peak_memory_reserved_gib

        target_tokens = train_tokens if train_tokens is not None else self._train_tokens

        if target_tokens is None:
            target_tokens = context.tokens_seen

        self._draw_dashboard(
            self._build_dashboard(
                context=context,
                train_tokens=target_tokens,
            )
        )

    # Evaluation

    def evaluation(
        self,
        *,
        context: TrainingContext,
        losses: dict[str, float],
    ) -> None:
        """Record evaluation and update dashboard state."""

        train_loss = losses["train"]
        val_loss = losses["val"]

        self._latest_train_loss = train_loss
        self._latest_val_loss = val_loss
        self._latest_eval_step = context.step

        self._latest_loss = train_loss

        current_lr = context.optimizer.param_groups[0]["lr"]

        self._write_event(
            "evaluation",
            step=context.step,
            tokens_seen=context.tokens_seen,
            train_loss=train_loss,
            val_loss=val_loss,
            learning_rate=current_lr,
        )

    def hellaswag_started(self, *, context: TrainingContext) -> None:
        self._hellaswag_running_step = context.step
        self.status(context=context)

    def hellaswag_finished(self) -> None:
        self._hellaswag_running_step = None

    def hellaswag(self, *, context: TrainingContext, scores: dict) -> None:
        """Record the benchmark separately from validation loss."""
        self._latest_hellaswag = dict(
            scores, step=context.step, tokens_seen=context.tokens_seen
        )
        config = context.train_config.hellaswag
        self._write_event(
            "hellaswag",
            step=context.step,
            tokens_seen=context.tokens_seen,
            **scores,
            dataset_path=config.path,
            max_examples=config.max_examples,
            dataset_sha256=context.hellaswag.dataset_sha256
            if context.hellaswag is not None
            else None,
            interval_tokens=config.interval_tokens,
            batch_size=config.batch_size,
            normalization="cleaned_ending_characters",
            protocol="zero_shot_sliding_context_v1",
        )

    def new_best(
        self,
        *,
        context: TrainingContext,
        val_loss: float,
    ) -> None:
        """Record a new best validation loss."""

        self._latest_val_loss = val_loss

        self._write_event(
            "new_best",
            step=context.step,
            tokens_seen=context.tokens_seen,
            val_loss=val_loss,
        )

    # Checkpoints

    def optimizer_update_skipped(self, *, context: TrainingContext) -> None:
        self._write_event(
            "optimizer_update_skipped",
            step=context.step,
            tokens_seen=context.tokens_seen,
            optimizer_updates=context.state.optimizer_updates,
            skipped_updates=context.state.skipped_updates,
            update_accounting_source=context.state.update_accounting_source,
        )

    def checkpoint(
        self,
        *,
        context: TrainingContext,
        path: str | Path,
    ) -> None:
        """Record checkpoint information."""

        train_ds = getattr(context, "train_ds", None)
        coverage_fn = getattr(train_ds, "coverage", None)

        data_coverage = (
            cast(EpochCoverage, coverage_fn()) if callable(coverage_fn) else None
        )

        self._write_event(
            "checkpoint",
            step=context.step,
            tokens_seen=context.tokens_seen,
            optimizer_updates=context.state.optimizer_updates,
            skipped_updates=context.state.skipped_updates,
            update_accounting_source=context.state.update_accounting_source,
            path=str(path),
            checkpoint_seconds=(context.profiler._checkpoint_timer.elapsed),
            data_coverage=data_coverage,
        )

    # Performance

    def performance_warmup_complete(
        self,
        *,
        context: TrainingContext,
    ) -> None:
        """Record performance warmup completion."""

        self._write_event(
            "performance_warmup_complete",
            step=context.step,
            tokens_seen=context.tokens_seen,
        )

    def performance_window(
        self,
        *,
        context: TrainingContext,
        final: bool,
        metrics,
        profile,
        peak_memory_allocated_gib: float,
        peak_memory_reserved_gib: float,
    ) -> None:
        """Record performance and update dashboard state."""

        self._latest_performance = profile

        self._latest_tokens_per_second = metrics.tokens_per_second

        self._latest_peak_memory_allocated = peak_memory_allocated_gib
        self._latest_peak_memory_reserved = peak_memory_reserved_gib

        self._write_event(
            "performance",
            step=context.step,
            tokens_seen=context.tokens_seen,
            final=final,
            profiled_steps=profile.steps,
            profiled_tokens=profile.tokens,
            tokens_per_second=(metrics.tokens_per_second),
            tokens_per_hour=(metrics.tokens_per_hour),
            peak_memory_gib=peak_memory_allocated_gib,
            peak_memory_allocated_gib=(peak_memory_allocated_gib),
            peak_memory_reserved_gib=(peak_memory_reserved_gib),
            end_to_end_tokens_per_second=(profile.tokens_per_second),
            end_to_end_tokens_per_hour=(profile.tokens_per_hour),
            **profile.timings(),
        )

    # Completion

    def complete(
        self,
        *,
        context: TrainingContext,
    ) -> None:
        """Record completion and print the final summary once."""

        if self._completed:
            return

        completion_fields: dict[str, Any] = {
            "step": context.step,
            "tokens_seen": context.tokens_seen,
            "optimizer_updates": context.state.optimizer_updates,
            "skipped_updates": context.state.skipped_updates,
            "update_accounting_source": context.state.update_accounting_source,
        }

        if self.profile_performance:
            profile = context.profiler.final_profile()
            completion_fields.update(
                profiled_steps=profile.steps,
                profiled_tokens=profile.tokens,
                end_to_end_tokens_per_second=(profile.tokens_per_second),
                training_tokens_per_second=(profile.training_tokens_per_second),
                **profile.timings(),
            )

        self._write_event(
            "run_complete",
            **completion_fields,
        )
        # Freeze output before printing the permanent summary.
        self._console._finish_dashboard()

        if self.profile_performance:
            self._console._print_final_summary(context)
        else:
            self._console._print_completion(context)
        # Only mark completion after terminal output succeeds.
        self._completed = True

        sys.stdout.flush()


class NullTrainingLogger:
    """No-op logger for non-zero distributed ranks."""

    def close(self) -> None:
        pass

    def run_start(self, *args, **kwargs) -> None:
        pass

    def resume(self, *args, **kwargs) -> None:
        pass

    def complete(self, *args, **kwargs) -> None:
        pass

    def maybe_status(self, *args, **kwargs) -> bool:
        return False

    def status(self, *args, **kwargs) -> None:
        pass

    def evaluation(self, *args, **kwargs) -> None:
        pass

    def hellaswag_started(self, *args, **kwargs) -> None:
        pass

    def hellaswag_finished(self) -> None:
        pass

    def hellaswag(self, *args, **kwargs) -> None:
        pass

    def new_best(self, *args, **kwargs) -> None:
        pass

    def optimizer_update_skipped(self, *, context) -> None:
        pass

    def checkpoint(self, *args, **kwargs) -> None:
        pass

    def performance_warmup_complete(self, *args, **kwargs) -> None:
        pass

    def performance_window(self, *args, **kwargs) -> None:
        pass
