"""Token-based training schedules."""

from __future__ import annotations

from dataclasses import dataclass


def get_next_boundary(
    current_tokens: int,
    interval_tokens: int,
) -> int:
    """Return the next token boundary."""

    if interval_tokens <= 0:
        raise ValueError("interval_tokens must be greater than zero.")

    return ((current_tokens // interval_tokens) + 1) * interval_tokens


def advance_boundary(
    boundary: int,
    current_tokens: int,
    interval_tokens: int,
) -> int:
    """Advance a boundary past the current position."""

    while boundary <= current_tokens:
        boundary += interval_tokens

    return boundary


@dataclass
class TokenScheduler:
    """Controls evaluation and checkpoint schedules."""

    eval_interval: int
    checkpoint_interval: int

    next_eval_tokens: int
    next_checkpoint_tokens: int

    @classmethod
    def create(
        cls,
        current_tokens: int,
        eval_interval: int,
        checkpoint_interval: int,
    ) -> TokenScheduler:
        """Create a scheduler."""

        return cls(
            eval_interval=eval_interval,
            checkpoint_interval=checkpoint_interval,
            next_eval_tokens=get_next_boundary(
                current_tokens,
                eval_interval,
            ),
            next_checkpoint_tokens=get_next_boundary(
                current_tokens,
                checkpoint_interval,
            ),
        )

    def should_evaluate(
        self,
        tokens_seen: int,
        train_tokens: int,
    ) -> bool:
        """Return whether evaluation is due."""

        return tokens_seen >= self.next_eval_tokens or tokens_seen >= train_tokens

    def should_checkpoint(
        self,
        tokens_seen: int,
        train_tokens: int,
    ) -> bool:
        """Return whether checkpointing is due."""

        return tokens_seen >= self.next_checkpoint_tokens or tokens_seen >= train_tokens

    def advance_evaluation(
        self,
        tokens_seen: int,
    ) -> None:
        """Advance evaluation boundary."""

        self.next_eval_tokens = advance_boundary(
            self.next_eval_tokens,
            tokens_seen,
            self.eval_interval,
        )

    def advance_checkpoint(
        self,
        tokens_seen: int,
    ) -> None:
        """Advance checkpoint boundary."""

        self.next_checkpoint_tokens = advance_boundary(
            self.next_checkpoint_tokens,
            tokens_seen,
            self.checkpoint_interval,
        )
