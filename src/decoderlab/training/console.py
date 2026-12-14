"""Console rendering, separate from event persistence and loss readback."""

from __future__ import annotations

import builtins
import math
import os
import sys
from dataclasses import dataclass
from typing import cast

import torch

from decoderlab.data.sampling import EpochCoverage
from decoderlab.observability.metrics import TrainingProfile
from decoderlab.runtime.precision import get_amp_dtype

from .context import TrainingContext


@dataclass(frozen=True)
class ProgressSnapshot:
    """Latest display values; building output does not mutate logging state."""

    loss: float | None
    tokens_per_second: float | None
    peak_memory_allocated: float | None
    peak_memory_reserved: float | None
    train_loss: float | None
    val_loss: float | None
    eval_step: int | None
    hellaswag: dict | None
    hellaswag_running_step: int | None
    profile: TrainingProfile | None
    profile_performance: bool


class ConsoleRenderer:
    """Own terminal capabilities and dashboard lifetime, never JSONL files."""

    DASHBOARD_WIDTH = 72

    def __init__(self, *, rank: int, interactive: bool) -> None:
        self.rank = rank
        self._interactive_terminal = interactive
        self._dashboard_lines: list[str] = []
        self._dashboard_active = False

    @staticmethod
    def _detect_interactive_terminal() -> bool:
        """Return True when stdout behaves like a real terminal."""

        if any(
            os.environ.get(name)
            for name in (
                "COLAB_RELEASE_TAG",
                "KAGGLE_KERNEL_RUN_TYPE",
                "KAGGLE_KERNEL_ID",
            )
        ):
            return False

        get_ipython = getattr(
            builtins,
            "get_ipython",
            None,
        )

        if get_ipython is not None:
            shell = get_ipython()
            if shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell":
                return False

        try:
            if not sys.stdout.isatty():
                return False
        except (AttributeError, OSError):
            return False

        # Some terminals explicitly report themselves as dumb.
        term = os.environ.get("TERM", "").lower()

        return term != "dumb"

    @staticmethod
    def _format_duration(
        seconds: float,
    ) -> str:
        seconds = max(
            0,
            int(seconds),
        )

        hours, remainder = divmod(
            seconds,
            3600,
        )

        minutes, seconds = divmod(
            remainder,
            60,
        )

        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    @staticmethod
    def _format_tokens(
        tokens: int,
    ) -> str:
        if tokens >= 1_000_000_000:
            return f"{tokens / 1e9:.2f}B"

        if tokens >= 1_000_000:
            return f"{tokens / 1e6:.2f}M"

        if tokens >= 1_000:
            return f"{tokens / 1e3:.2f}K"

        return str(tokens)

    def _dashboard_cursor_to_start(self) -> None:
        """Move from below the dashboard to its first line."""

        if not self._dashboard_active:
            return

        if not self._interactive_terminal:
            return

        line_count = len(self._dashboard_lines)

        if line_count > 0:
            sys.stdout.write(f"\033[{line_count}A")

        sys.stdout.write("\r")

    def _erase_dashboard(self) -> None:
        """Erase the current dashboard.

        Only used for an interactive terminal.
        """

        if not self._dashboard_active:
            return

        if not self._interactive_terminal:
            return

        self._dashboard_cursor_to_start()

        line_count = len(self._dashboard_lines)

        for index in range(line_count):
            sys.stdout.write("\033[2K\r")

            if index < line_count - 1:
                sys.stdout.write("\n")

        if line_count > 1:
            sys.stdout.write(f"\033[{line_count - 1}A")

        sys.stdout.write("\r")
        sys.stdout.flush()

    def _draw_dashboard(
        self,
        lines: list[str],
    ) -> None:
        """Draw or redraw the live dashboard."""

        if self.rank != 0:
            return
        # Interactive terminal

        if self._interactive_terminal:
            if self._dashboard_active:
                self._erase_dashboard()

            for line in lines:
                sys.stdout.write("\033[2K" + line + "\n")

            sys.stdout.flush()

            self._dashboard_lines = list(lines)
            self._dashboard_active = True
            return
        # Non-interactive output
        #
        # Colab / Kaggle / redirected stdout / notebook output.
        #
        # Do NOT emit ANSI cursor-control sequences here.
        # They can appear literally in captured notebook output.

        print("-" * self.DASHBOARD_WIDTH)
        print("DECODER LAB TRAINING - LIVE")
        print("-" * self.DASHBOARD_WIDTH)

        for line in lines[2:]:
            print(line)

        sys.stdout.flush()

        # Notebook output is permanent, but completion still needs its state.
        self._dashboard_lines = list(lines)
        self._dashboard_active = True

    def _stop_dashboard(self) -> None:
        """Remove the dashboard on an interactive terminal.

        In non-interactive environments there is nothing to erase.
        Existing notebook output is intentionally left untouched.
        """

        if not self._dashboard_active:
            return
        # Non-interactive environments

        if not self._interactive_terminal:
            self._dashboard_lines = []
            self._dashboard_active = False
            return
        # Interactive terminal

        self._dashboard_cursor_to_start()

        line_count = len(self._dashboard_lines)

        for index in range(line_count):
            sys.stdout.write("\033[2K")

            if index < line_count - 1:
                sys.stdout.write("\n")

        if line_count > 1:
            sys.stdout.write(f"\033[{line_count - 1}A")

        sys.stdout.write("\r")

        # Leave cursor below the dashboard.
        sys.stdout.write("\n")

        sys.stdout.flush()

        self._dashboard_lines = []
        self._dashboard_active = False

    def _finish_dashboard(self) -> None:
        """Freeze visible output so subsequent cleanup cannot erase it."""

        if not self._dashboard_active:
            return

        if self._interactive_terminal:
            # _draw_dashboard() always leaves the cursor on the
            # line immediately below the dashboard.
            #
            # Add one blank line before permanent final output.
            sys.stdout.write("\n")
            sys.stdout.flush()

        else:
            # Non-interactive output already has normal newlines.
            print()
            sys.stdout.flush()
        self._dashboard_active = False

    def _print_training_header(
        self,
        *,
        context: TrainingContext,
        train_tokens: int,
        tokens_per_step: int,
    ) -> None:
        """Print permanent startup information."""

        config = context.train_config
        model = context.raw_model
        tokenizer = context.tokenizer
        gpt_config = context.gpt_config
        device = context.device
        scheduler_config = config.lr_scheduler

        print()
        print("=" * 64)
        print("TRAINING RUN")
        print("=" * 64)
        print()

        print("Hardware")

        print(f"  PyTorch        : {torch.__version__}")

        print(f"  CUDA available : {torch.cuda.is_available()}")

        print(f"  CUDA version   : {torch.version.cuda}")

        print(f"  GPU count      : {torch.cuda.device_count()}")

        if torch.device(device).type == "cuda":
            print(f"  GPU            : {torch.cuda.get_device_name(device)}")

        print(f"  Device         : {device}")

        print()

        print("Model")

        print(f"  Parameters     : {model.num_parameters():,}")

        print(f"  Vocabulary     : {tokenizer.vocab_size:,}")

        print(f"  Block size     : {gpt_config.block_size:,}")

        print(f"  Embedding      : {gpt_config.n_embd:,}")

        print(f"  Layers         : {gpt_config.n_layer}")

        print(f"  Heads          : {gpt_config.n_head}")

        print()

        print("Training")

        print(f"  Target tokens  : {train_tokens:,}")

        print(f"  Starting step  : {context.step:,}")

        print(f"  Tokens seen    : {context.tokens_seen:,}")

        print(f"  Tokens / step  : {tokens_per_step:,}")

        remaining_tokens = max(
            0,
            train_tokens - context.tokens_seen,
        )

        print(f"  Remaining      : {remaining_tokens:,}")

        amp_dtype = get_amp_dtype(device, precision=config.precision)

        print(f"  AMP            : {amp_dtype if amp_dtype else 'disabled'}")

        print(f"  Compile        : {'enabled' if config.compile else 'disabled'}")

        print(f"  LR scheduler   : {scheduler_config.type}")

        print(f"  LR warmup      : {scheduler_config.warmup_tokens:,} tokens")

        print(f"  LR minimum     : {scheduler_config.min_learning_rate:.2e}")

        print()
        print("=" * 64)
        print()

        sys.stdout.flush()

    def _print_completion(
        self,
        context: TrainingContext,
    ) -> None:
        """Print the completion status without profiling details."""

        print()
        print("=" * 64)
        print("TRAINING COMPLETE")
        print("=" * 64)
        print()
        print(f"Final step       : {context.step:,}")
        print(f"Final tokens     : {context.tokens_seen:,}")
        print()
        sys.stdout.flush()

    def _print_final_summary(
        self,
        context: TrainingContext,
    ) -> None:
        """Print the final training summary once."""

        profile = context.profiler.final_profile()

        print()
        print("=" * 64)
        print("FINAL PERFORMANCE SUMMARY")
        print("=" * 64)
        print()

        print(f"Profiled steps   : {profile.steps:,}")

        print(f"Profiled tokens  : {profile.tokens:,}")

        print()

        print(f"End-to-end       : {profile.tokens_per_second:,.0f} tok/s")

        print(f"                   {profile.tokens_per_hour / 1e6:.2f}M tok/h")

        print(f"Train-step       : {profile.training_tokens_per_second:,.0f} tok/s")

        print(f"                   {profile.training_tokens_per_hour / 1e6:.2f}M tok/h")

        print()
        print("Timing")

        print(f"  Total          : {profile.total_seconds:.2f}s")

        print(f"  Training (incl. data): {profile.training_seconds:.2f}s")

        print(f"  Data prep      : {profile.data_seconds:.2f}s")

        print(f"  Transfer/wait  : {profile.device_transfer_seconds:.2f}s")

        print(f"  Forward        : {profile.forward_seconds:.2f}s")

        print(f"  Backward       : {profile.backward_seconds:.2f}s")

        print(f"  Optimizer      : {profile.optimizer_seconds:.2f}s")

        print(f"  Evaluation     : {profile.evaluation_seconds:.2f}s")

        print(f"    Loss eval    : {profile.loss_evaluation_seconds:.2f}s")
        print(f"    HellaSwag    : {profile.hellaswag_seconds:.2f}s")

        print(f"  Checkpoint     : {profile.checkpoint_seconds:.2f}s")

        print()
        print("=" * 64)
        print("TRAINING COMPLETE")
        print("=" * 64)
        print()

        print(f"Final step       : {context.step:,}")

        print(f"Final tokens     : {context.tokens_seen:,}")

        print()

        sys.stdout.flush()

    def _build_dashboard(
        self,
        *,
        context: TrainingContext,
        train_tokens: int,
        elapsed: float,
        state: ProgressSnapshot,
    ) -> list[str]:
        """Build the complete live dashboard."""

        current_lr = context.optimizer.param_groups[0]["lr"]

        progress = min(
            context.tokens_seen / max(train_tokens, 1),
            1.0,
        )

        bar_width = 30

        filled = int(progress * bar_width)

        progress_bar = "#" * filled + "." * (bar_width - filled)

        lines: list[str] = []
        # Header

        lines.append("DECODER LAB TRAINING - LIVE")

        lines.append("")
        # Progress

        lines.append(
            f"Step      : "
            f"{context.step:,} / "
            f"{self._format_tokens(train_tokens)} tokens target"
        )

        lines.append(
            f"Tokens    : "
            f"{self._format_tokens(context.tokens_seen)} / "
            f"{self._format_tokens(train_tokens)} "
            f"({progress * 100:.1f}%)"
        )

        lines.append(f"Progress  : [{progress_bar}]")

        coverage_fn = getattr(getattr(context, "train_ds", None), "coverage", None)
        if callable(coverage_fn):
            coverage = cast(EpochCoverage, coverage_fn())
            fraction = min(max(coverage["epoch_fraction"], 0.0), 1.0)
            filled_data = int(fraction * bar_width)
            data_bar = "#" * filled_data + "." * (bar_width - filled_data)
            lines.append(
                f"Data epoch: {coverage['completed_epochs'] + 1:,} "
                f"({coverage['completed_epochs']:,} completed)"
            )
            lines.append(f"Data pass : [{data_bar}] {fraction:.1%}")
            lines.append(
                f"Sequences : {coverage['sequence_position']:,}/{coverage['sequences_per_epoch']:,} in epoch"
            )

        remaining = max(
            0,
            train_tokens - context.tokens_seen,
        )

        lines.append(f"Remaining : {self._format_tokens(remaining)}")

        lines.append("")
        # Current training status

        loss_text = f"{state.loss:.4f}" if state.loss is not None else "-"

        def format_ppl(loss: float | None) -> str:
            if loss is None:
                return "pending"
            try:
                return f"{math.exp(loss):.2f}"
            except OverflowError:
                return "inf"

        live_ppl_text = format_ppl(state.loss)
        val_ppl_text = format_ppl(state.val_loss)

        throughput_text = (
            f"{state.tokens_per_second:,.0f} tok/s"
            if state.tokens_per_second is not None
            else "-"
        )

        lines.append(f"Loss      : {loss_text}")
        lines.append(f"PPL       : {live_ppl_text}")

        lines.append(f"LR        : {current_lr:.2e}")

        lines.append(f"Throughput: {throughput_text}")

        lines.append(f"Elapsed   : {self._format_duration(elapsed)}")

        lines.append("")
        # Latest evaluation

        lines.append("LATEST EVALUATION")

        if state.train_loss is not None and state.val_loss is not None:
            lines.append(f"  Train loss : {state.train_loss:.4f}")

            lines.append(f"  Val loss   : {state.val_loss:.4f}")

            lines.append(f"  Val PPL    : {val_ppl_text}")

            if state.eval_step is not None:
                lines.append(f"  Loss step  : {state.eval_step:,}")
        else:
            lines.append("  Loss eval  : pending")
            lines.append(f"  Val PPL    : {val_ppl_text}")

        if state.hellaswag is not None:
            scores = state.hellaswag
            lines.append(
                f"  HellaSwag  : acc {scores['accuracy']:.2%} | norm {scores['accuracy_norm']:.2%}"
            )
            lines.append(
                f"  Hella data : {scores['examples']:,} examples | step {scores['step']:,} "
                f"| tokens {scores['tokens_seen']:,}"
            )
        elif getattr(context, "hellaswag", None) is not None:
            lines.append("  HellaSwag  : pending")
        if state.hellaswag_running_step is not None:
            lines.append(
                f"  Hella status: evaluating step {state.hellaswag_running_step:,}..."
            )

        if state.profile_performance:
            lines.append("")
            lines.append("LATEST PERFORMANCE")

            profile = state.profile
            if profile is not None:
                lines.extend(
                    [
                        (
                            f"  Training rate : "
                            f"{profile.training_tokens_per_second:,.0f} tok/s"
                        ),
                        (f"  End-to-end rate: {profile.tokens_per_second:,.0f} tok/s"),
                        (f"  Window        : {profile.total_seconds:.2f}s"),
                        (f"  Training (incl. data): {profile.training_seconds:.2f}s"),
                        (f"  Data prep     : {profile.data_seconds:.2f}s"),
                        (f"  Transfer/wait : {profile.device_transfer_seconds:.2f}s"),
                        (f"  Forward       : {profile.forward_seconds:.2f}s"),
                        (f"  Backward      : {profile.backward_seconds:.2f}s"),
                        (f"  Optimizer     : {profile.optimizer_seconds:.2f}s"),
                        (f"  Evaluation    : {profile.evaluation_seconds:.2f}s"),
                        (f"    Loss eval   : {profile.loss_evaluation_seconds:.2f}s"),
                        (f"    HellaSwag   : {profile.hellaswag_seconds:.2f}s"),
                        (f"  Checkpoint    : {profile.checkpoint_seconds:.2f}s"),
                    ]
                )

                if state.peak_memory_allocated is not None:
                    lines.append(
                        "  PyTorch VRAM peak (alloc/resv): "
                        f"{state.peak_memory_allocated:.2f}/"
                        f"{state.peak_memory_reserved:.2f} GiB"
                    )
            else:
                lines.append("  No performance window yet")

        return lines

    def print_resume(
        self,
        *,
        context: TrainingContext,
        current_lr: float,
        amp_dtype: torch.dtype | None,
    ) -> None:
        """Print permanent resume information after the dashboard is removed."""
        config = context.train_config
        print()
        print("=" * 64)
        print("RESUMING DECODER LAB TRAINING")
        print("=" * 64)
        print()

        print(f"  Checkpoint     : {context.out_dir}")

        print(f"  Device         : {context.device}")

        print(f"  Starting step  : {context.step:,}")

        print(f"  Tokens seen    : {context.tokens_seen:,}")

        print(f"  Best val loss  : {context.best_val_loss:.4f}")

        print(f"  Learning rate  : {current_lr:.2e}")

        print(f"  AMP            : {amp_dtype if amp_dtype else 'disabled'}")

        print(f"  Compile        : {'enabled' if config.compile else 'disabled'}")

        print(
            f"  Profiling      : "
            f"{'enabled' if config.profile_performance else 'disabled'}"
        )

        print()
        print("=" * 64)
        print()
