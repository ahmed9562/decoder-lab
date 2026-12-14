"""Logits processors for DecoderLab generation."""

import torch

from decoderlab.generation.validation import (
    require_finite_number,
    require_positive_integer,
)


class RepetitionPenaltyProcessor:
    """Penalize tokens that have already appeared."""

    def __init__(
        self,
        penalty: float = 1.1,
        window: int | None = None,
    ):
        require_finite_number(penalty, "penalty")
        if penalty <= 0:
            raise ValueError("penalty must be > 0")

        if window is not None:
            require_positive_integer(window, "window")

        self.penalty = penalty
        self.window = window

    def __call__(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:

        if self.penalty == 1.0:
            return logits

        if self.window is not None:
            input_ids = input_ids[:, -self.window :]

        logits = logits.clone()

        for batch_idx in range(logits.size(0)):
            tokens = input_ids[batch_idx].unique()

            token_logits = logits[batch_idx, tokens]

            logits[batch_idx, tokens] = torch.where(
                token_logits < 0,
                token_logits * self.penalty,
                token_logits / self.penalty,
            )

        return logits


class FrequencyPenaltyProcessor:
    """Penalize tokens proportionally to their frequency."""

    def __init__(self, penalty: float = 0.1):
        require_finite_number(penalty, "penalty")
        self.penalty = penalty

    def __call__(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:

        if self.penalty == 0:
            return logits

        counts = torch.zeros_like(logits)

        counts.scatter_add_(
            dim=1,
            index=input_ids,
            src=torch.ones_like(input_ids, dtype=logits.dtype),
        )

        return logits - self.penalty * counts


class PresencePenaltyProcessor:
    """Penalize tokens that have appeared at least once."""

    def __init__(self, penalty: float = 0.1):
        require_finite_number(penalty, "penalty")
        self.penalty = penalty

    def __call__(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:

        if self.penalty == 0:
            return logits

        mask = torch.zeros_like(logits, dtype=torch.bool)

        mask.scatter_(
            dim=1,
            index=input_ids,
            value=True,
        )

        return logits - self.penalty * mask.to(logits.dtype)
