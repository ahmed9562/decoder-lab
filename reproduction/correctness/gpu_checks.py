"""GPU ONLY: bounded CUDA checks. Never run automatically or from CPU tests.

No downloads. Original checkpoint is read-only. Every invocation needs an explicit
GPU execution flag and a fresh output directory outside the input bundle.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import os
import time

ROOT = Path(__file__).resolve().parents[2]


def safe_output(output, artifacts):
    output, artifacts = output.resolve(), artifacts.resolve()
    protected = (artifacts, (ROOT / "runs/checkpoint10B").resolve())
    if any(
        output == p or output in p.parents or p in output.parents for p in protected
    ):
        raise ValueError("Output must be separate from protected/input artifact trees")
    if output.exists():
        raise FileExistsError(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument(
        "--case",
        required=True,
        choices=["inference", "cache", "parity", "amp", "throughput", "overhead"],
    )
    parser.add_argument("--artifacts", type=Path, default=ROOT / "runs/checkpoint10B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--hellaswag-path", type=Path)
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--prefetch", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument(
        "--compile-mode",
        default="eager",
        choices=["eager", "default", "reduce-overhead", "max-autotune-no-cudagraphs"],
    )
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--prompt", default="The purpose of education is")
    parser.add_argument("--max-seconds", type=float, default=900)
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("GPU execution required: explicit --run-gpu is required")
    if os.environ.get("DECODERLAB_DDP_CPU") == "1":
        parser.error("Unset DECODERLAB_DDP_CPU before an selected GPU experiment")
    if (
        args.steps < 1
        or args.steps > 200
        or not 0 <= args.warmup <= 100
        or args.max_seconds <= 0
    ):
        parser.error(
            "Use 1..200 measured steps, 0..100 warmup steps, positive time budget"
        )
    if (
        min(args.microbatch, args.accumulation, args.eval_batches, args.max_examples)
        < 1
        or args.prefetch < 0
    ):
        parser.error(
            "Batch counts/example count must be positive; prefetch nonnegative"
        )
    output = safe_output(args.output, args.artifacts)
    sys.path.insert(0, str(ROOT / "src"))
    import math

    import torch

    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.model import DecoderLab
    from decoderlab.runtime.distributed import barrier, destroy_ddp, initialize_ddp
    from decoderlab.runtime.rng import set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA environment is required")
    distributed = initialize_ddp(backend="nccl")
    rank = distributed.rank
    if not distributed.enabled:
        torch.cuda.set_device(0)
    device = f"cuda:{distributed.local_rank}"
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    barrier()
    started = time.monotonic()
    result = {
        "case": args.case,
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "rank": rank,
        "world_size": distributed.world_size,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(distributed.local_rank),
        "classification": "Measured GPU result",
        "measurements": [],
        "status": "running",
    }
    prefetch = None
    try:
        set_seed(args.seed + rank)
        config, saved, tokenizer, checkpoint = load_best_model(args.artifacts, "cpu")
        result["input_checkpoint_sha256"] = _hash(args.artifacts / "best.pt")
        result["input_tokenizer_sha256"] = _hash(args.artifacts / "tokenizer.json")
        result["model_configuration"] = vars(config)
        result["source_model_sha256"] = _hash(ROOT / "src/decoderlab/model.py")

        def deadline():
            if time.monotonic() - started > args.max_seconds:
                raise TimeoutError("Experiment time budget exceeded")

        def timed(name, operation):
            deadline()
            torch.cuda.synchronize()
            tick = time.perf_counter()
            value = operation()
            torch.cuda.synchronize()
            result["measurements"].append(
                {"name": name, "seconds": time.perf_counter() - tick}
            )
            deadline()
            return value

        if args.case in {"inference", "cache", "parity"}:
            if distributed.world_size != 1:
                raise ValueError(
                    "Inference/parity diagnostics use a single selected GPU"
                )
            model = DecoderLab(config).to(device).eval()
            model.load_state_dict(checkpoint["model"])
            from decoderlab.generation import GenerationConfig

            prompt = torch.tensor([tokenizer.encode(args.prompt)], device=device)
            if args.case == "inference":
                with torch.inference_mode():
                    logits, _ = model(prompt[:, -config.block_size :])
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite inference logits")
                tokens = timed(
                    "greedy_generation",
                    lambda: model.generate(
                        prompt, 32, config=GenerationConfig(sampling=False)
                    ),
                )
                result["text"] = tokenizer.decode(tokens[0].tolist())
                result["passed"] = tokens.shape[1] == prompt.shape[1] + 32
            elif args.case == "cache":
                results = []
                # Include a prompt that begins at context saturation.
                for length in (min(8, config.block_size), config.block_size):
                    ids = (
                        torch.arange(length, device=device).reshape(1, -1)
                        % config.vocab_size
                    )
                    a = timed(
                        "cached_generation",
                        lambda ids=ids: model.generate(
                            ids,
                            16,
                            config=GenerationConfig(sampling=False),
                            use_cache=True,
                        ),
                    )
                    b = timed(
                        "uncached_generation",
                        lambda ids=ids: model.generate(
                            ids,
                            16,
                            config=GenerationConfig(sampling=False),
                            use_cache=False,
                        ),
                    )
                    results.append(
                        {"prompt_length": length, "equal": bool(torch.equal(a, b))}
                    )
                result["comparisons"], result["passed"] = (
                    results,
                    all(r["equal"] for r in results),
                )
            else:
                if args.hellaswag_path is None:
                    raise ValueError(
                        "Provide local --hellaswag-path; no download occurs"
                    )
                from decoderlab.evaluation.hellaswag import (
                    clean_text,
                    encode_example,
                    score_choices,
                )
                from reproduction.shared.hellaswag_reference_policy import (
                    encode_pair,
                    score_fixed_window,
                )

                result["dataset_sha256"] = _hash(args.hellaswag_path)
                rows = []
                with args.hellaswag_path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        deadline()
                        record = json.loads(line)
                        example = encode_example(record, tokenizer)
                        legacy = score_choices(
                            model, example, config.block_size, 8, device
                        )
                        prompt_text = clean_text(
                            record["activity_label"]
                            + ": "
                            + record["ctx_a"]
                            + " "
                            + record["ctx_b"].capitalize()
                        )
                        references = []
                        for ending in record["endings"]:
                            context, continuation = encode_pair(
                                tokenizer, prompt_text, " " + clean_text(ending)
                            )
                            references.append(
                                {
                                    "context": list(context),
                                    "ending": list(continuation),
                                    "score": score_fixed_window(
                                        model,
                                        context,
                                        continuation,
                                        config.block_size,
                                        device,
                                    )
                                    if len(continuation) <= config.block_size
                                    else None,
                                }
                            )
                        rows.append(
                            {
                                "index": len(rows),
                                "label": example.label,
                                "project_scores": legacy,
                                "project_context": list(example.context),
                                "project_endings": example.endings,
                                "reference_policy": references,
                            }
                        )
                        if len(rows) >= args.max_examples:
                            break
                (output / "parity_diagnostic.json").write_text(
                    json.dumps(rows, indent=2)
                )
                result["passed"] = bool(rows)
                result["reference_harness_result"] = (
                    "GPU execution required: compare against actual pinned harness; mirror diagnostic is not harness parity"
                )
        elif args.case == "amp":
            from decoderlab.training.step import apply_optimizer_step

            # Controlled skip verifies the mechanism, not the historical 57-step cause.
            layer = torch.nn.Linear(4, 4).to(device)
            optimizer = torch.optim.AdamW(layer.parameters(), lr=0.001, fused=True)
            scaler = torch.amp.GradScaler("cuda")
            applied = []
            scales = []
            for index in range(4):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = layer(torch.ones(2, 4, device=device)).square().mean()
                if index == 1:
                    loss = loss * float("inf")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                before = scaler.get_scale()
                applied.append(apply_optimizer_step(optimizer, scaler))
                scales.append({"before": before, "after": scaler.get_scale()})
            result["applied_updates"] = applied
            result["scale_history"] = scales
            result["optimizer_steps"] = sorted(
                {float(s["step"]) for s in optimizer.state.values()}
            )
            result["passed"] = (
                applied[1] is False
                and any(applied)
                and all(step == sum(applied) for step in result["optimizer_steps"])
            )
        else:
            if args.data is None:
                raise ValueError("Provide local prepared --data; no download occurs")
            from decoderlab.data.prefetch import BatchPrefetcher
            from decoderlab.training.checkpoint import save_training_checkpoint
            from decoderlab.training.evaluation import evaluate
            from decoderlab.training.initialization import create_fresh_context
            from decoderlab.training.logger import NullTrainingLogger
            from decoderlab.training.step import training_step

            # Fresh benchmark optimizer/schedule; does not claim resume of final state.
            saved.tokens_path = str(args.data)
            saved.tokenizer_path = str(args.artifacts / "tokenizer.json")
            saved.out_dir = str(output / "checkpoint")
            saved.device = "cuda"
            saved.profile_performance = False
            saved.compile = args.compile_mode != "eager"
            saved.compile_mode = args.compile_mode if saved.compile else "default"
            saved.batch_size = args.microbatch
            saved.gradient_accumulation_steps = args.accumulation
            saved.seed = args.seed
            saved.sampling.seed = args.seed
            saved.prefetch_batches = args.prefetch
            saved.eval_iters = args.eval_batches
            saved.preload = False
            saved.hellaswag.enabled = False
            context = create_fresh_context(config, saved, distributed)
            context.raw_model.load_state_dict(checkpoint["model"])
            result["dataset_identity"] = {
                "train": context.train_ds.identity,
                "validation": context.val_ds.identity,
            }
            result["optimizer_configuration"] = {
                "learning_rate": saved.learning_rate,
                "weight_decay": saved.weight_decay,
                "betas": saved.betas,
                "warmup_tokens": saved.lr_scheduler.warmup_tokens,
                "min_learning_rate": saved.lr_scheduler.min_learning_rate,
                "precision": "float16 autocast",
            }
            if args.prefetch:
                prefetch = BatchPrefetcher(
                    context.train_ds, args.microbatch, args.prefetch
                )
                context.batch_prefetch = prefetch

            def update():
                training_step(context)
                context.advance_step()

            for _attempt in range(10):
                timed("initialization_update", update)
                if context.optimizer.state:
                    break
            else:
                raise RuntimeError(
                    "No applied optimizer update after ten initialization attempts; refuse misleading checkpoint timing"
                )
            result["initialization_attempts"] = _attempt + 1
            if args.case == "throughput":
                for _ in range(args.warmup):
                    deadline()
                    update()
                torch.cuda.reset_peak_memory_stats()
                result["window_start_tokens"] = context.tokens_seen

                def window():
                    for _ in range(args.steps):
                        deadline()
                        update()

                timed("measured_training_window", window)
                elapsed = result["measurements"][-1]["seconds"]
                result.update(
                    tokens=args.steps * context.global_tokens_per_step,
                    window_end_tokens=context.tokens_seen,
                    tokens_per_second=args.steps
                    * context.global_tokens_per_step
                    / elapsed,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    optimizer_updates=context.state.optimizer_updates,
                    skipped_updates=context.state.skipped_updates,
                )
            else:
                result["validation_scores"] = timed(
                    "validation_both_splits", lambda: evaluate(context)
                )
                if not all(
                    math.isfinite(v) for v in result["validation_scores"].values()
                ):
                    raise ValueError("Non-finite validation scores")
                if args.hellaswag_path is not None:
                    from decoderlab.config import HellaSwagConfig
                    from decoderlab.evaluation.hellaswag import HellaSwagEvaluator

                    evaluator = HellaSwagEvaluator(
                        HellaSwagConfig(
                            enabled=True,
                            path=str(args.hellaswag_path),
                            max_examples=args.max_examples,
                            batch_size=8,
                        ),
                        tokenizer,
                        config.block_size,
                    )
                    result["hellaswag_scores"] = timed(
                        "hellaswag",
                        lambda: evaluator.evaluate(
                            context.raw_model,
                            device,
                            rank=rank,
                            world_size=distributed.world_size,
                        ),
                    )
                timed(
                    "checkpoint_with_initialized_optimizer",
                    lambda: save_training_checkpoint(context, NullTrainingLogger()),
                )
            result["passed"] = True
        if not result.get("passed"):
            raise AssertionError(
                "Experiment acceptance check failed; inspect rank report"
            )
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="failed", passed=False, error=repr(exc))
        raise
    finally:
        if prefetch is not None:
            prefetch.close()
        result["total_wall_seconds"] = time.monotonic() - started
        (output / f"rank-{rank}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        destroy_ddp()


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
