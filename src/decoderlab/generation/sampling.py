"""Sampling utilities for DecoderLab generation."""

import torch
import torch.nn.functional as F


class MultinomialSampler:
    """Sample tokens according to their probability distribution."""

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:

        probs = F.softmax(logits, dim=-1)

        return torch.multinomial(
            probs,
            num_samples=1,
        )


class GreedySampler:
    """Always select the most probable token."""

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:

        return torch.argmax(
            logits,
            dim=-1,
            keepdim=True,
        )


def sample_next_token(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    processors: list | None = None,
    warpers: list | None = None,
    sampler=None,
) -> torch.Tensor:
    """Apply processors, warpers, and sample the next token."""

    if processors is not None:
        for processor in processors:
            logits = processor(logits, input_ids)

    if warpers is not None:
        for warper in warpers:
            logits = warper(logits)

    if sampler is None:
        sampler = MultinomialSampler()

    return sampler(logits)
