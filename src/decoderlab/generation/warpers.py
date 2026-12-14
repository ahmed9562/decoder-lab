"""Logits warpers for DecoderLab generation."""

from typing import Protocol

import torch
import torch.nn.functional as F

from decoderlab.generation.validation import (
    require_finite_number,
    require_positive_integer,
)


class LogitsWarper(Protocol):
    def __call__(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor: ...


class TemperatureWarper:
    """Scale logits according to sampling temperature."""

    def __init__(self, temperature: float = 1.0):
        require_finite_number(temperature, "temperature")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")

        self.temperature = temperature

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:

        if self.temperature == 1.0:
            return logits

        return logits / self.temperature


class TopKWarper:
    """Keep only the K most probable tokens."""

    def __init__(self, top_k: int | None = None):
        if top_k is not None:
            require_positive_integer(top_k, "top_k")

        self.top_k = top_k

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:

        if self.top_k is None:
            return logits

        k = min(self.top_k, logits.size(-1))

        values, _ = torch.topk(
            logits,
            k,
            dim=-1,
        )

        threshold = values[..., -1, None]

        return logits.masked_fill(
            logits < threshold,
            float("-inf"),
        )


class TopPWarper:
    """Nucleus sampling: keep the smallest set of tokens
    whose cumulative probability reaches top_p.
    """

    def __init__(self, top_p: float = 0.9):
        require_finite_number(top_p, "top_p")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

        self.top_p = top_p

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:

        if self.top_p == 1.0:
            return logits

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1,
        )

        sorted_probs = F.softmax(
            sorted_logits,
            dim=-1,
        )

        cumulative_probs = torch.cumsum(
            sorted_probs,
            dim=-1,
        )

        sorted_indices_to_remove = cumulative_probs > self.top_p

        # Keep the first token that crosses the threshold.
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()

        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = torch.zeros_like(
            logits,
            dtype=torch.bool,
        ).scatter(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove,
        )

        return logits.masked_fill(
            indices_to_remove,
            float("-inf"),
        )


class MinPWarper:
    """Remove tokens whose probability is too small
    relative to the most probable token.
    """

    def __init__(self, min_p: float = 0.05):
        require_finite_number(min_p, "min_p")
        if not 0 <= min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")

        self.min_p = min_p

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:

        if self.min_p == 0:
            return logits

        probs = F.softmax(logits, dim=-1)

        max_probs = probs.max(
            dim=-1,
            keepdim=True,
        ).values

        threshold = max_probs * self.min_p

        return logits.masked_fill(
            probs < threshold,
            float("-inf"),
        )
