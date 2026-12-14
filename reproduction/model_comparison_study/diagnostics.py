"""Subset numerical diagnostics, separate from publication quality evaluation."""

import json
from collections import deque
from pathlib import Path


def token_input(context, ending, cap):
    return (list(context) + list(ending))[-(cap + 1) :][:-1]


def matched_capture(lm, pairs):
    """Independently reduce exact logits from actual harness forward batches.

    This validates scoring/index selection, not an independent model forward.
    No captured vocabulary-logit tensors are retained after each callback.
    """
    import torch
    from lm_eval.api.instance import Instance  # pyright: ignore[reportMissingImports] -- optional reproduction setup

    encoded = [lm._encode_pair(*pair) for pair in pairs]
    for context, ending in encoded:
        if not context or not ending or len(ending) > lm.max_length:
            raise ValueError("Unsupported empty/overlong continuation")
    # Exact pinned HFLM _collate key, with stable tie order and logits_cache=False.
    order = deque(
        sorted(
            range(len(encoded)),
            key=lambda i: (
                -len(encoded[i][0] + encoded[i][1]),
                tuple(encoded[i][0] + encoded[i][1]),
            ),
        )
    )
    independent: dict[int, tuple[float, bool]] = {}
    geometry = []
    original = lm._model_call

    def capture(inputs, *args, **kwargs):
        logits = original(inputs, *args, **kwargs)
        cpu = inputs.detach().cpu().tolist()
        assignments = []
        for row, tokens in enumerate(cpu):
            # Different-length inputs have zero right-padding in pinned HFLM.
            if not order:
                raise ValueError("Harness emitted extra model rows")
            index = order.popleft()
            key = tuple(
                token_input(encoded[index][0], encoded[index][1], lm.max_length)
            )
            if list(key) != tokens[: len(key)] or any(
                t != 0 for t in tokens[len(key) :]
            ):
                raise ValueError(
                    "Harness batch order/padding differs from pinned expected inputs"
                )
            ending = encoded[index][1]
            positions = logits[row, len(key) - len(ending) : len(key)].float()
            targets = torch.tensor(ending, dtype=torch.long, device=logits.device)
            selected = positions.log_softmax(-1).gather(1, targets[:, None])
            independent[index] = (
                float(selected.sum()),
                bool((positions.argmax(-1) == targets).all()),
            )
            assignments.append(
                {
                    "request": index,
                    "input_length": len(key),
                    "scored_positions": len(ending),
                    "score_start": len(key) - len(ending),
                    "score_stop": len(key),
                    "target_ids": list(ending),
                }
            )
        geometry.append(
            {"shape": list(inputs.shape), "input_ids": cpu, "assignments": assignments}
        )
        return logits

    lm._model_call = capture
    try:
        requests = [
            Instance(request_type="loglikelihood", doc={}, arguments=pair, idx=i)
            for i, pair in enumerate(pairs)
        ]
        actual = lm.loglikelihood(requests)
    finally:
        lm._model_call = original
    if len(independent) != len(pairs):
        raise ValueError("Not all harness requests were captured")
    expected = [independent[i] for i in range(len(pairs))]
    deltas = [abs(a[0] - b[0]) for a, b in zip(actual, expected, strict=True)]
    flags = all(a[1] == b[1] for a, b in zip(actual, expected, strict=True))
    return {
        "scores": [a[0] for a in actual],
        "max_abs_matched_difference": max(deltas),
        "all_greedy_flags_match": flags,
        "matched_gate_passed": max(deltas) <= 0.001 and flags,
        "forward_geometry": geometry,
    }


def answers(scores, docs):
    if len(scores) != 4 * len(docs):
        raise ValueError("Four choices per question required")
    raw = []
    norm = []
    margins = []
    for index, doc in enumerate(docs):
        values = scores[4 * index : 4 * index + 4]
        normalized = [v / len(c) for v, c in zip(values, doc["choices"], strict=True)]
        raw.append(max(range(4), key=values.__getitem__))
        norm.append(max(range(4), key=normalized.__getitem__))
        ranked = sorted(values, reverse=True)
        ranked_norm = sorted(normalized, reverse=True)
        margins.append(
            {
                "raw": ranked[0] - ranked[1],
                "normalized": ranked_norm[0] - ranked_norm[1],
            }
        )
    return {"raw": raw, "normalized": norm, "margins": margins}


def perturbations(lm, pairs, indices):
    import torch

    rows = []
    for index in indices:
        context, ending = lm._encode_pair(*pairs[index])
        tokens = token_input(context, ending, lm.max_length)
        base = None
        for batch, padding in [
            (1, 0),
            (1, min(32, lm.max_length - len(tokens))),
            (4, 0),
            (4, min(32, lm.max_length - len(tokens))),
        ]:
            inputs = torch.zeros(
                (batch, len(tokens) + padding), dtype=torch.long, device=lm.device
            )
            inputs[0, : len(tokens)] = torch.tensor(tokens, device=lm.device)
            with torch.inference_mode():
                logits = (
                    lm.model(inputs)
                    .logits[0, len(tokens) - len(ending) : len(tokens)]
                    .float()
                )
                if base is None:
                    base = logits.clone()
                target = torch.tensor(ending, dtype=torch.long, device=lm.device)
                scores = {
                    str(dtype): float(
                        logits.to(dtype)
                        .log_softmax(-1)
                        .gather(1, target[:, None])
                        .sum()
                    )
                    for dtype in (torch.float32, torch.float64)
                }
                rows.append(
                    {
                        "request": index,
                        "batch": batch,
                        "right_padding": padding,
                        "companion_rows": "zero token rows" if batch > 1 else "none",
                        "max_abs_logit_difference_vs_unpadded_B1": float(
                            (logits - base).abs().max()
                        ),
                        "score_postprocessing": scores,
                    }
                )
    return rows


def run_diagnostics(lm, settings, job, lock, report, output):
    from adapter import hflm
    from datasets import Dataset
    from lm_eval.tasks.hellaswag.utils import process_docs  # pyright: ignore[reportMissingImports] -- optional reproduction setup
    from setup_resources import sha, write

    base = Path(settings["quality_output"])
    prior = json.loads(
        (base / (job["model"] + "-full") / "report.json").read_text(encoding="utf-8")
    )
    parent = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if (
        prior["artifacts"] != report["artifacts"]
        or prior["dataset_sha256"] != report["dataset_sha256"]
        or prior["harness_commit"] != report["harness_commit"]
        or prior["versions"] != report["versions"]
    ):
        raise ValueError("Part 1/2 model, data, harness or package identity changed")
    if parent["plan"]["settings"]["batch_size"] != 1:
        raise ValueError("Part 1 must be B1")
    if parent["source_sha256"] != {
        p.relative_to(settings["repo"]).as_posix(): sha(p)
        for p in (Path(settings["repo"]) / "src/decoderlab").rglob("*.py")
    }:
        raise ValueError("Part 1/2 DecoderLab source identity changed")
    raw = [
        json.loads(line)
        for line in Path(lock["dataset"]["path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    count = settings["diagnostic_examples"]
    if count > len(raw):
        raise ValueError("Diagnostic count exceeds dataset")
    docs = list(process_docs(Dataset.from_list(raw[:count])))
    pairs = [(doc["query"], " " + choice) for doc in docs for choice in doc["choices"]]
    results = {}
    for batch in (1, 4):
        print("Matched geometry and subset scoring, B", batch, flush=True)
        current = hflm(
            lm.model, lm.tokenizer, batch_size=batch, max_length=settings["context"]
        )
        results[str(batch)] = matched_capture(current, pairs)
        write(output / "matched_geometry.json", results)
    a, b = answers(results["1"]["scores"], docs), answers(results["4"]["scores"], docs)
    changes = [
        {
            "question": i,
            "label": int(doc["label"]),
            "B1_raw": a["raw"][i],
            "B4_raw": b["raw"][i],
            "B1_normalized": a["normalized"][i],
            "B4_normalized": b["normalized"][i],
            "B1_margins": a["margins"][i],
            "B4_margins": b["margins"][i],
        }
        for i, doc in enumerate(docs)
        if a["raw"][i] != b["raw"][i] or a["normalized"][i] != b["normalized"][i]
    ]
    delta = [
        abs(x - y)
        for x, y in zip(results["1"]["scores"], results["4"]["scores"], strict=True)
    ]
    extra = bool(changes) or max(delta) > 0.001
    follow = []
    if extra:
        indices = sorted(range(len(delta)), key=lambda i: delta[i], reverse=True)[:8]
        follow = perturbations(lm, pairs, indices)
        write(output / "padding_precision.json", follow)
    # Also relate diagnostic B1 to the identical first questions in the full B1 run.
    full = {
        r["id"]: r
        for r in json.loads(
            (base / (job["model"] + "-full") / "predictions.json").read_text(
                encoding="utf-8"
            )
        )
    }
    drift = max(
        abs(value - full[i]["scores"][c])
        for i in range(count)
        for c, value in enumerate(results["1"]["scores"][4 * i : 4 * i + 4])
    )
    return {
        "examples": count,
        "requests": len(pairs),
        "matched_B1_passed": results["1"]["matched_gate_passed"],
        "matched_B4_passed": results["4"]["matched_gate_passed"],
        "max_abs_B1_B4_likelihood_difference": max(delta),
        "raw_answers_changed": sum(
            x != y for x, y in zip(a["raw"], b["raw"], strict=True)
        ),
        "normalized_answers_changed": sum(
            x != y for x, y in zip(a["normalized"], b["normalized"], strict=True)
        ),
        "changed_questions": changes,
        "conditional_padding_precision_ran": extra,
        "conditional_cases": len(follow),
        "max_abs_B1_difference_vs_part1_subset": drift,
        "scope": "First fixed subset only; no full-file batch-invariance or independent-forward correctness claim. FP64 changes postprocessing only, not model forward.",
    }
