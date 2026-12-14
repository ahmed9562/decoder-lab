"""Fresh-process single/distributed evaluator with timed scoring and untimed parity."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

from runner import sha256, write_json


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--request", type=Path, required=True)
    return parser


def synthetic_examples(example):
    from engine import baseline_module

    cls = baseline_module().Example
    source = example.context + example.endings[0]

    def tokens(count):
        return tuple(source[i % len(source)] for i in range(count))

    cases = []
    for context, sizes in ((3, (1, 4, 19, 7)), (15, (1, 2, 4, 8)), (18, (1, 3, 8, 22))):
        cases.append(
            cls(
                tokens(context),
                tuple(tokens(n) for n in sizes),
                tuple(2 * n for n in sizes),
                0,
            )
        )
    boundary = cls(
        tokens(1020), tuple(tokens(n) for n in (1, 2, 4, 8)), (2, 4, 8, 16), 0
    )
    return [
        ("short-window overflow and padding", cases, 16),
        ("trained-context boundary", [boundary], 1024),
    ]


def main():
    args = argument_parser().parse_args()
    if not args.run_gpu:
        raise RuntimeError("GPU execution required: --run-gpu required")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    settings, job = request["settings"], request["job"]
    if job["category"] == "integration":
        from integration import run_cycle

        run_cycle(request, args.request.parent)
        return
    sys.path.insert(0, str(Path(settings["repo"]) / "src"))
    import torch
    import torch.distributed as dist
    from engine import compare, evaluate, load_examples, metrics, workload

    from decoderlab.checkpoints.io import artifact_paths
    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.model import DecoderLab

    rank = int(os.environ.get("RANK", "0")) if settings["ranks"] > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if settings["ranks"] > 1 else 0
    directory = args.request.parent
    path = directory / f"rank-{rank}.json"
    root = Path(settings["output"])
    report = {
        "rank": rank,
        "status": "loading",
        "job": job,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    write_json(path, report)
    try:
        if (
            not torch.cuda.is_available()
            or torch.cuda.device_count() < settings["ranks"]
        ):
            raise RuntimeError("Requested CUDA GPUs are unavailable; no CPU fallback")
        torch.set_num_threads(1)
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if settings["ranks"] > 1:
            dist.init_process_group("nccl", device_id=device)

        def barrier():
            if settings["ranks"] > 1:
                dist.barrier(device_ids=[local_rank])

        def reduce(tensor, op):
            if settings["ranks"] > 1:
                dist.all_reduce(tensor, op=op)
            return tensor

        config, _, tokenizer, state = load_best_model(settings["checkpoint"], "cpu")
        if config.block_size != 1024:
            raise ValueError("Study targets the final 1024-token context")
        cfg_path, tok_path = artifact_paths(settings["checkpoint"], state)
        artifacts = {
            "model": sha256(Path(settings["checkpoint"]) / "best.pt"),
            "config": sha256(cfg_path),
            "tokenizer": sha256(tok_path),
            "dataset": sha256(settings["data"]),
        }
        torch.manual_seed(settings["seed"])
        model = DecoderLab(config)
        model.load_state_dict(state["model"])
        model = model.to(device).eval()
        checkpoint_step = state.get("step")
        del state
        count = settings["examples"] if job["category"] != "full" else 0
        examples, indices = load_examples(
            settings["data"], tokenizer, count, settings["seed"]
        )
        encoded = [[e.context, e.endings, e.lengths, e.label] for e in examples]
        fingerprint = hashlib.sha256(
            json.dumps([indices, encoded], separators=(",", ":")).encode()
        ).hexdigest()
        owned = list(range(rank, len(examples), settings["ranks"]))
        local = [examples[i] for i in owned]
        report.update(
            status="running",
            gpu=torch.cuda.get_device_name(device),
            artifacts=artifacts,
            parameters=model.num_parameters(),
            input_fingerprint=fingerprint,
            global_examples=len(examples),
            local_examples=len(local),
            checkpoint_step=checkpoint_step,
        )
        write_json(path, report)

        def full_scores(local_scores):
            result = torch.zeros((len(examples), 4), dtype=torch.float64, device=device)
            if owned:
                result[owned] = torch.tensor(
                    local_scores, dtype=torch.float64, device=device
                )
            reduce(result, dist.ReduceOp.SUM)
            return result.cpu().tolist()

        def save_reference(name, scores):
            if rank == 0:
                write_json(
                    root / name,
                    {
                        "artifacts": artifacts,
                        "input_fingerprint": fingerprint,
                        "indices": indices,
                        "scores": scores,
                        "metrics": metrics(scores, examples),
                    },
                )
            barrier()

        def reference(name):
            payload = json.loads((root / name).read_text(encoding="utf-8"))
            if (
                payload["artifacts"] != artifacts
                or payload["input_fingerprint"] != fingerprint
            ):
                raise ValueError(
                    "Reference artifact/tokenization/subset identity mismatch"
                )
            return [payload["scores"][i] for i in owned]

        with torch.inference_mode():
            if job["category"] == "correctness":
                print(
                    "Computing frozen screening reference",
                    len(local),
                    "local questions",
                    flush=True,
                )
                scores = evaluate(
                    model, local, mode="baseline", batch_size=4, device=str(device)
                )
                save_reference("reference-screen.json", full_scores(scores))
                gate_local = local[: job["gate_examples"]]
                tests = [
                    ("real examples", gate_local, config.block_size),
                    *synthetic_examples(examples[0]),
                ]
                configs = [
                    ("selected", 4, 0),
                    ("bucketed", 4, 0),
                    ("bucketed", 16, 0),
                    ("both", 16, 0),
                    ("both", 4, 64),
                    ("both", 16, 256),
                    ("both", 16, 1024),
                ]
                report["checks"] = []
                for label, subset, block_size in tests:
                    baseline = evaluate(
                        model,
                        subset,
                        mode="baseline",
                        batch_size=4,
                        block_size=block_size,
                        device=str(device),
                    )
                    for mode, batch, chunk in configs:
                        observed = evaluate(
                            model,
                            subset,
                            mode=mode,
                            batch_size=batch,
                            chunk_size=chunk,
                            block_size=block_size,
                            device=str(device),
                        )
                        check = compare(
                            observed, baseline, subset, atol=settings["likelihood_atol"]
                        )
                        report["checks"].append(
                            {
                                "case": label,
                                "mode": mode,
                                "batch": batch,
                                "chunk": chunk,
                                **check,
                            }
                        )
                        write_json(path, report)
                        print(label, mode, batch, chunk, check["passed"], flush=True)
                passed = reduce(
                    torch.tensor(
                        int(all(c["passed"] for c in report["checks"])), device=device
                    ),
                    dist.ReduceOp.MIN,
                )
                if not bool(passed.item()):
                    raise AssertionError(
                        "Likelihood/answer gate failed; do not auto-relax tolerances"
                    )
            else:
                kwargs = {
                    "mode": job["mode"],
                    "batch_size": job["batch_size"],
                    "chunk_size": job["chunk_size"],
                    "device": str(device),
                }
                report["workload"] = workload(
                    local,
                    job["mode"],
                    job["batch_size"],
                    job["chunk_size"],
                    config.block_size,
                )
                ref_name = (
                    "reference-screen.json"
                    if job["category"] == "screen"
                    else "reference-full.json"
                )
                baseline_full = job["category"] == "full" and job["role"] == "reference"
                expected = None if baseline_full else reference(ref_name)
                print("Warmup", flush=True)
                evaluate(model, local[: job["warmup_local_examples"]], **kwargs)
                barrier()
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                scores = evaluate(model, local, **kwargs)
                observed_metrics = (
                    metrics(scores, local)
                    if local
                    else {"predictions": [], "normalized_predictions": []}
                )
                counts = torch.tensor(
                    [
                        sum(
                            p == e.label
                            for p, e in zip(
                                observed_metrics["predictions"], local, strict=True
                            )
                        ),
                        sum(
                            p == e.label
                            for p, e in zip(
                                observed_metrics["normalized_predictions"],
                                local,
                                strict=True,
                            )
                        ),
                        len(local),
                    ],
                    dtype=torch.int64,
                    device=device,
                )
                reduce(counts, dist.ReduceOp.SUM)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                elapsed = float(
                    reduce(
                        torch.tensor(elapsed, dtype=torch.float64, device=device),
                        dist.ReduceOp.MAX,
                    ).item()
                )
                correct, normalized, total = counts.cpu().tolist()
                report["measurement"] = {
                    "seconds": elapsed,
                    "examples": total,
                    "examples_per_second": total / elapsed,
                    "accuracy": correct / total,
                    "accuracy_norm": normalized / total,
                }
                if baseline_full:
                    save_reference(ref_name, full_scores(scores))
                    expected = scores
                check = compare(
                    scores, expected, local, atol=settings["likelihood_atol"]
                )
                max_difference = float(
                    reduce(
                        torch.tensor(
                            check["max_abs_likelihood_difference"],
                            dtype=torch.float64,
                            device=device,
                        ),
                        dist.ReduceOp.MAX,
                    ).item()
                )
                all_passed = bool(
                    reduce(
                        torch.tensor(int(check["passed"]), device=device),
                        dist.ReduceOp.MIN,
                    ).item()
                )
                report["parity"] = {
                    **check,
                    "passed": all_passed,
                    "max_abs_likelihood_difference": max_difference,
                }
                write_json(path, report)
                gathered = full_scores(scores)
                if rank == 0:
                    write_json(
                        directory / "scores.json",
                        {"indices": indices, "scores": gathered},
                    )
                if not all_passed:
                    raise AssertionError(
                        "Timed run changed candidate likelihoods or per-question predictions"
                    )
        report["status"] = "completed"
    except BaseException as exc:
        report.update(
            status="oom" if isinstance(exc, torch.OutOfMemoryError) else "failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        try:
            report["failure_allocated_bytes"] = torch.cuda.memory_allocated()
            report["failure_reserved_bytes"] = torch.cuda.memory_reserved()
        except RuntimeError:
            pass
        raise
    finally:
        write_json(path, report)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
