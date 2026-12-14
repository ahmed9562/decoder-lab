from __future__ import annotations

import math

import torch


class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_steps: int,
        total_steps: int,
        min_lr: float,
        base_lrs: list[float] | None = None,
    ) -> None:
        self.optimizer = optimizer

        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr

        self.step_num = 0

        if base_lrs is None:
            self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        else:
            if len(base_lrs) != len(optimizer.param_groups):
                raise ValueError(
                    "Number of base learning rates "
                    "does not match optimizer "
                    "parameter groups."
                )

            self.base_lrs = list(base_lrs)

        self._set_lr(self._calculate_lrs())

    def _calculate_lrs(self) -> list[float]:
        """Calculate learning rates for current step."""

        if self.warmup_steps > 0 and self.step_num < self.warmup_steps:
            progress = (self.step_num + 1) / self.warmup_steps

            progress = min(
                progress,
                1.0,
            )

            return [base_lr * progress for base_lr in self.base_lrs]

        if self.total_steps <= self.warmup_steps:
            return [self.min_lr for _ in self.base_lrs]

        progress = (self.step_num - self.warmup_steps) / (
            self.total_steps - self.warmup_steps
        )

        progress = min(
            max(progress, 0.0),
            1.0,
        )

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return [
            self.min_lr + (base_lr - self.min_lr) * cosine for base_lr in self.base_lrs
        ]

    def _set_lr(
        self,
        learning_rates: list[float],
    ) -> None:
        """Set optimizer learning rates."""

        for group, lr in zip(
            self.optimizer.param_groups,
            learning_rates,
            strict=True,
        ):
            group["lr"] = lr

    def step(self) -> None:
        """Advance the scheduler by one optimizer step."""

        self.step_num += 1

        self._set_lr(self._calculate_lrs())

    def get_last_lr(self) -> list[float]:
        """Return current learning rates."""

        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        """Return scheduler state."""

        return {
            "step_num": self.step_num,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr": self.min_lr,
            "base_lrs": self.base_lrs,
        }

    def load_state_dict(
        self,
        state_dict: dict,
    ) -> None:
        """Restore scheduler state."""

        self.step_num = state_dict["step_num"]
        self.warmup_steps = state_dict["warmup_steps"]
        self.total_steps = state_dict["total_steps"]
        self.min_lr = state_dict["min_lr"]
        self.base_lrs = list(state_dict["base_lrs"])

        self._set_lr(self._calculate_lrs())
