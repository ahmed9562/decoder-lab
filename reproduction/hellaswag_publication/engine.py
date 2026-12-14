"""Reproduction HellaSwag ablations; the release evaluator remains unchanged."""

import ast
import hashlib
import importlib.util
import json
import random
import sys
from dataclasses import dataclass
from importlib.machinery import SourceFileLoader
from pathlib import Path

import torch
from torch.nn import functional as F


class BaselineLoader(SourceFileLoader):
    """Resolve the frozen distributed-helper import without changing its bytes."""

    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)

    def source_to_code(self, data, path, *, _optimize=-1):
        tree = ast.parse(data, filename=path)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 1
                and node.module == "training.ddp"
            ):
                node.module = "runtime.distributed"
        return compile(tree, path, "exec", dont_inherit=True, optimize=_optimize)


def baseline_module():
    path = Path(__file__).with_name("baseline_hellaswag.txt")
    expected = json.loads(path.with_name("BASELINE.json").read_text(encoding="utf-8"))[
        "baseline_sha256"
    ]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Frozen baseline hash mismatch")
    name = "decoderlab._hellaswag_efficiency_baseline"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, path, loader=BaselineLoader(name, str(path))
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_examples(path, tokenizer, count, seed=42):
    records = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if count < 0 or count > len(records):
        raise ValueError("Requested examples exceed local file; no silent truncation")
    indices = (
        sorted(random.Random(seed).sample(range(len(records)), count))
        if count
        else list(range(len(records)))
    )
    encode = baseline_module().encode_example
    return [encode(records[i], tokenizer) for i in indices], indices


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


def hidden_forward(model, inputs):
    """The release's ordinary noncached forward, stopping before lm_head."""
    length = inputs.size(1)
    if length > model.block_size:
        raise ValueError("Scoring window exceeds context")
    x = model.drop(model.token_embedding(inputs))
    cos = model.rope.cos[:length].to(device=x.device, dtype=x.dtype)
    sin = model.rope.sin[:length].to(device=x.device, dtype=x.dtype)
    for block in model.blocks:
        x, _ = block(x, cos, sin, past_key_value=None, use_cache=False)
    return model.ln_f(x)


def _score_jobs(model, jobs, question_count, batch_size, selected, chunk_size, device):
    scores = torch.zeros((question_count, 4), dtype=torch.float64, device=device)
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        width = max(len(job.tokens) for job in batch)
        inputs = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        for row, job in enumerate(batch):
            inputs[row, : len(job.tokens)] = torch.tensor(
                job.tokens, dtype=torch.long, device=device
            )
        if selected:
            hidden = hidden_forward(model, inputs)
            row_indices = torch.tensor(
                [row for row, job in enumerate(batch) for _ in job.positions],
                device=device,
            )
            positions = torch.tensor(
                [position for job in batch for position in job.positions], device=device
            )
            targets = torch.tensor(
                [target for job in batch for target in job.targets], device=device
            )
            picked = hidden[row_indices, positions]
            token_losses = torch.empty(
                targets.numel(), dtype=torch.float32, device=device
            )
            size = chunk_size or targets.numel()
            for offset in range(0, targets.numel(), size):
                # Keep no vocabulary-logit reference across chunks.
                chunk_logits = model.lm_head(picked[offset : offset + size]).float()
                token_losses[offset : offset + size] = F.cross_entropy(
                    chunk_logits, targets[offset : offset + size], reduction="none"
                )
                del chunk_logits
            job_losses = torch.zeros(len(batch), dtype=torch.float64, device=device)
            job_losses.scatter_add_(0, row_indices, token_losses.double())
            del hidden, picked, token_losses
        else:
            logits, _ = model(inputs)
            job_losses = torch.stack(
                [
                    F.cross_entropy(
                        logits[row, list(job.positions)].float(),
                        torch.tensor(job.targets, dtype=torch.long, device=device),
                        reduction="sum",
                    ).double()
                    for row, job in enumerate(batch)
                ]
            )
            del logits
        question_ids = torch.tensor([job.question for job in batch], device=device)
        choice_ids = torch.tensor([job.choice for job in batch], device=device)
        scores.index_put_((question_ids, choice_ids), -job_losses, accumulate=True)
    return scores.cpu().tolist()


@torch.inference_mode()
def evaluate(
    model, examples, *, mode, batch_size=4, chunk_size=0, block_size=None, device="cpu"
):
    if mode not in {"baseline", "selected", "pooled", "both", "bucketed"}:
        raise ValueError(mode)
    if batch_size < 1 or chunk_size < 0 or (chunk_size and mode != "both"):
        raise ValueError(
            "Positive batch and nonnegative chunks; chunking applies to combined mode"
        )
    if model.training:
        raise ValueError("Evaluation model must already be in eval mode")
    block_size = block_size or model.block_size
    if not examples:
        return []
    if mode == "baseline":
        return [
            baseline_module().score_choices(
                model, example, block_size, batch_size, device
            )
            for example in examples
        ]
    if mode == "selected":
        return [
            _score_jobs(
                model, jobs_for(example, 0, block_size), 1, batch_size, True, 0, device
            )[0]
            for example in examples
        ]
    jobs = [
        job
        for index, example in enumerate(examples)
        for job in jobs_for(example, index, block_size)
    ]
    if mode == "bucketed":
        jobs = sorted(jobs, key=lambda job: len(job.tokens))
    return _score_jobs(
        model,
        jobs,
        len(examples),
        batch_size,
        mode in {"both", "bucketed"},
        chunk_size,
        device,
    )


def metrics(scores, examples):
    if len(scores) != len(examples) or not examples:
        raise ValueError("Score/example count mismatch")
    predictions, normalized = [], []
    for values, example in zip(scores, examples, strict=True):
        predictions.append(max(range(4), key=lambda i: values[i]))
        normalized.append(max(range(4), key=lambda i: values[i] / example.lengths[i]))
    return {
        "accuracy": sum(
            p == e.label for p, e in zip(predictions, examples, strict=True)
        )
        / len(examples),
        "accuracy_norm": sum(
            p == e.label for p, e in zip(normalized, examples, strict=True)
        )
        / len(examples),
        "predictions": predictions,
        "normalized_predictions": normalized,
        "examples": len(examples),
    }


def workload(examples, mode, batch_size, chunk_size, block_size):
    groups = [jobs_for(e, i, block_size) for i, e in enumerate(examples)]
    if mode in {"pooled", "both", "bucketed"}:
        groups = [[job for group in groups for job in group]]
        if mode == "bucketed":
            groups[0].sort(key=lambda job: len(job.tokens))
    stats = {
        "forward_calls": 0,
        "head_calls": 0,
        "candidate_window_jobs": 0,
        "useful_input_tokens": 0,
        "padded_input_tokens": 0,
        "scored_positions": 0,
        "max_projected_positions_per_call": 0,
    }
    for group in groups:
        for offset in range(0, len(group), batch_size):
            batch = group[offset : offset + batch_size]
            width = max(len(job.tokens) for job in batch)
            scored = sum(len(job.positions) for job in batch)
            selected = mode in {"selected", "both", "bucketed"}
            projected = scored if selected else len(batch) * width
            chunk = chunk_size or projected
            stats["forward_calls"] += 1
            stats["head_calls"] += (projected + chunk - 1) // chunk if selected else 1
            stats["candidate_window_jobs"] += len(batch)
            stats["useful_input_tokens"] += sum(len(job.tokens) for job in batch)
            stats["padded_input_tokens"] += len(batch) * width
            stats["scored_positions"] += scored
            stats["max_projected_positions_per_call"] = max(
                stats["max_projected_positions_per_call"], min(chunk, projected)
            )
    return stats


def compare(scores, reference, examples, *, atol=0.001):
    if len(scores) != len(reference):
        raise ValueError("Reference size mismatch")
    a, b = (
        torch.tensor(scores, dtype=torch.float64),
        torch.tensor(reference, dtype=torch.float64),
    )
    actual, expected = metrics(scores, examples), metrics(reference, examples)
    finite = bool(torch.isfinite(a).all())
    difference = float((a - b).abs().max())
    same_answers = (
        actual["predictions"] == expected["predictions"]
        and actual["normalized_predictions"] == expected["normalized_predictions"]
    )
    return {
        "passed": finite and difference <= atol and same_answers,
        "finite": finite,
        "max_abs_likelihood_difference": difference,
        "atol": atol,
        "all_question_predictions_match": same_answers,
        "accuracy": actual["accuracy"],
        "accuracy_norm": actual["accuracy_norm"],
        "examples": len(examples),
    }
