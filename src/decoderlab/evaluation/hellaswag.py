"""Offline zero-shot HellaSwag evaluation with ending-only likelihoods.

Input is the official labeled validation JSONL format. Training does not download
anything. Prompt cleanup and character normalization follow lm-evaluation-harness;
see docs/RESULTS.md for scoring and finite-context qualifications.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F

from decoderlab.config import HellaSwagConfig
from decoderlab.runtime.distributed import all_reduce_sum


class TextEncoder(Protocol):
    def encode(self, text: str) -> list[int]: ...


@dataclass(frozen=True)
class Example:
    context: tuple[int, ...]
    endings: tuple[tuple[int, ...], ...]
    lengths: tuple[int, ...]
    label: int


def clean_text(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def encode_example(record: dict, tokenizer: TextEncoder) -> Example:
    if not isinstance(record, dict):
        raise TypeError("Example must be an object")
    for key in ("ctx_a", "ctx_b", "activity_label"):
        if not isinstance(record.get(key), str):
            raise TypeError(f"Missing string field: {key}")
    endings = record.get("endings")
    if (
        not isinstance(endings, list)
        or len(endings) != 4
        or any(not isinstance(e, str) for e in endings)
    ):
        raise ValueError("endings must contain exactly four strings")
    label = record.get("label")
    if type(label) is int:
        gold = label
    elif isinstance(label, str) and label in {"0", "1", "2", "3"}:
        gold = int(label)
    else:
        raise ValueError(
            "label must be 0, 1, 2 or 3; unlabeled test data is unsupported"
        )
    if gold not in range(4):
        raise ValueError("label must be 0, 1, 2 or 3")
    prompt = clean_text(
        record["activity_label"]
        + ": "
        + record["ctx_a"]
        + " "
        + record["ctx_b"].capitalize()
    )
    choices = [clean_text(ending) for ending in endings]
    if not prompt or any(not choice for choice in choices):
        raise ValueError("Context and cleaned endings must not be empty")
    context = tuple(tokenizer.encode(prompt))
    tokens = tuple(tuple(tokenizer.encode(" " + choice)) for choice in choices)
    if not context or any(not ending for ending in tokens):
        raise ValueError("Tokenizer produced an empty context or ending")
    return Example(context, tokens, tuple(len(choice) for choice in choices), gold)


@dataclass(frozen=True)
class Job:
    question: int
    choice: int
    tokens: tuple[int, ...]
    positions: tuple[int, ...]
    targets: tuple[int, ...]


def jobs_for(example, question, block_size):
    """Same prefix and sliding-window boundaries as frozen score_choices."""
    jobs = []
    for choice, ending in enumerate(example.endings):
        tokens = example.context + ending
        first = len(example.context)
        prefix_end = min(len(tokens) - 1, block_size)
        if first <= prefix_end:
            jobs.append(
                Job(
                    question,
                    choice,
                    tokens[:prefix_end],
                    tuple(range(first - 1, prefix_end)),
                    tokens[first : prefix_end + 1],
                )
            )
        for target in range(max(first, block_size + 1), len(tokens)):
            window = tokens[max(0, target - block_size) : target]
            jobs.append(
                Job(question, choice, window, (len(window) - 1,), (tokens[target],))
            )
    return jobs


def _score_jobs(model, jobs, question_count, batch_size, device):
    scores = torch.zeros((question_count, 4), dtype=torch.float64, device=device)
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        width = max(len(job.tokens) for job in batch)
        inputs = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        for row, job in enumerate(batch):
            inputs[row, : len(job.tokens)] = torch.tensor(
                job.tokens, dtype=torch.long, device=device
            )
        rows = torch.tensor(
            [row for row, job in enumerate(batch) for _ in job.positions],
            dtype=torch.long,
            device=device,
        )
        positions = torch.tensor(
            [p for job in batch for p in job.positions], dtype=torch.long, device=device
        )
        targets = torch.tensor(
            [t for job in batch for t in job.targets], dtype=torch.long, device=device
        )
        if getattr(model, "supports_logits_positions", False):
            logits, _ = model(inputs, logits_positions=(rows, positions))
        else:
            # Preserve compatibility with causal scoring models exposing only forward(inputs).
            full_logits, _ = model(inputs)
            if full_logits is None:
                raise ValueError("Model did not return logits for HellaSwag evaluation")
            logits = full_logits[rows, positions]
            del full_logits
        if logits is None:
            raise ValueError("Model did not return logits for HellaSwag evaluation")
        losses = F.cross_entropy(logits.float(), targets, reduction="none")
        job_losses = torch.zeros(len(batch), dtype=torch.float64, device=device)
        job_losses.scatter_add_(0, rows, losses.double())
        question_ids = torch.tensor([job.question for job in batch], device=device)
        choice_ids = torch.tensor([job.choice for job in batch], device=device)
        scores.index_put_((question_ids, choice_ids), -job_losses, accumulate=True)
        del logits, losses
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite model scores during HellaSwag evaluation")
    return scores.cpu().tolist()


@torch.inference_mode()
def score_examples(
    model, examples, block_size, batch_size, device, *, batching="per_example"
):
    """Score ending tokens; pooling/sorting never changes question or choice identity.

    Batch size counts candidate windows, not questions. Length sorting is stable
    and local to the supplied rank partition. DecoderLab projects selected hidden
    states only; compatible third-party models may fall back to full logits.
    """
    if batching not in {"per_example", "cross_example", "length_bucketed"}:
        raise ValueError("Invalid HellaSwag batching strategy")
    if batch_size < 1 or block_size < 1:
        raise ValueError("Batch and context sizes must be positive")
    if not examples:
        return []
    if batching == "per_example":
        return [
            _score_jobs(model, jobs_for(example, 0, block_size), 1, batch_size, device)[
                0
            ]
            for example in examples
        ]
    jobs = [
        job
        for i, example in enumerate(examples)
        for job in jobs_for(example, i, block_size)
    ]
    if batching == "length_bucketed":
        jobs.sort(key=lambda job: len(job.tokens))
    return _score_jobs(model, jobs, len(examples), batch_size, device)


@torch.inference_mode()
def score_choices(
    model, example: Example, block_size: int, batch_size: int, device: str
) -> list[float]:
    """Ending-only likelihoods with bounded sliding context and no truncation."""
    return score_examples(model, [example], block_size, batch_size, device)[0]


class HellaSwagEvaluator:
    """Validate/tokenize a fixed prefix once; evaluate independently of training data."""

    def __init__(
        self, config: HellaSwagConfig, tokenizer: TextEncoder, block_size: int
    ):
        if not config.enabled:
            raise ValueError("Do not construct a HellaSwag evaluator when disabled")
        config.__post_init__()
        self.config = config
        self.block_size = block_size
        self.examples: list[Example] = []
        path_value = config.path
        if path_value is None:
            raise ValueError("HellaSwag path is required when enabled")
        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(
                f"HellaSwag validation JSONL not found: {path}. Download it separately; see docs/RESULTS.md"
            )
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    self.examples.append(encode_example(json.loads(line), tokenizer))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(
                        f"Invalid HellaSwag example at {path}:{line_number}: {exc}"
                    ) from exc
                if config.max_examples and len(self.examples) >= config.max_examples:
                    break
        if not self.examples:
            raise ValueError(f"HellaSwag file contains no examples: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self.dataset_sha256 = digest.hexdigest()

    @torch.inference_mode()
    def evaluate(
        self, model, device: str, *, rank=0, world_size=1, precision="fp32"
    ) -> dict[str, float | int]:
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid HellaSwag rank/world_size")
        from decoderlab.runtime.precision import get_amp_dtype

        amp_dtype = get_amp_dtype(device, precision=precision)
        was_training = model.training
        model.eval()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        try:
            # Each rank scores a disjoint slice; ranks with no examples still reduce.
            local = self.examples[rank::world_size]
            with torch.autocast(
                device_type=device.split(":")[0],
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                all_scores = score_examples(
                    model,
                    local,
                    self.block_size,
                    self.config.batch_size,
                    device,
                    batching=self.config.batching,
                )
            for example, scores in zip(local, all_scores, strict=True):
                prediction = max(range(4), key=lambda i: scores[i])
                normalized = max(range(4), key=lambda i: scores[i] / example.lengths[i])
                totals += torch.tensor(
                    [prediction == example.label, normalized == example.label, 1],
                    dtype=torch.float64,
                    device=device,
                )
            totals = all_reduce_sum(totals)
            count = int(totals[2].item())
            if count == 0:
                raise ValueError("No HellaSwag examples were evaluated")
            return {
                "accuracy": totals[0].item() / count,
                "accuracy_norm": totals[1].item() / count,
                "examples": count,
            }
        finally:
            model.train(was_training)
