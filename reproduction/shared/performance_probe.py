"""GPU ONLY: matched performance/scaling probes; no downloads or historical writes.

Each invocation is a fresh process. This harness does not alter package source.
The legacy-control observer is an explicit temporary experimental replacement of
the skip-observation helper only; it is not execution of historical source.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import time

ROOT = Path(__file__).resolve().parents[2]
TODO = "GPU execution required"


def optimizer_count(optimizer):
    values = {
        int(item["step"].item() if hasattr(item["step"], "item") else item["step"])
        for item in optimizer.state.values()
        if "step" in item
    }
    if len(values) != 1:
        raise ValueError(
            "Require a uniform initialized optimizer counter for this probe"
        )
    return values.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu", action="store_true")
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--hellaswag-path", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["train", "quality"], default="train")
    p.add_argument(
        "--compile-mode",
        choices=["eager", "reduce-overhead"],
        default="reduce-overhead",
    )
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--prefetch", type=int, default=0)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--initialization", type=int, default=10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--detailed-profiler", action="store_true")
    p.add_argument(
        "--monitoring",
        action="store_true",
        help="Integrated profiler plus normal rank-zero dashboard/JSONL window",
    )
    p.add_argument(
        "--observer", choices=["current", "legacy-control"], default="current"
    )
    p.add_argument(
        "--capture", choices=["none", "nsys", "ncu", "torch"], default="none"
    )
    p.add_argument("--logit-atol", type=float, default=0.001)
    p.add_argument("--logit-rtol", type=float, default=0.001)
    args = p.parse_args()
    if not args.run_gpu:
        p.error(TODO + ": explicit --run-gpu required")
    if os.environ.get("DECODERLAB_DDP_CPU") == "1":
        p.error("Unset DECODERLAB_DDP_CPU for GPU experiments")
    if (
        min(args.microbatch, args.accumulation, args.steps, args.initialization) < 1
        or args.warmup < 0
        or args.prefetch < 0
    ):
        p.error(
            "Positive batch/attempt counts and nonnegative warmup/prefetch required"
        )
    from reproduction.correctness.gpu_checks import _hash, safe_output

    output = safe_output(args.output, args.artifacts)
    if args.data:
        data = args.data.resolve()
        if output == data or data in output.parents or output in data.parents:
            p.error("Output overlaps prepared data")
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.runtime.distributed import barrier, destroy_ddp, initialize_ddp
    from decoderlab.runtime.rng import set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU substitution")
    distributed = initialize_ddp(backend="nccl")
    rank = distributed.rank
    torch.cuda.set_device(distributed.local_rank)
    device = f"cuda:{distributed.local_rank}"
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    barrier()
    started = time.monotonic()
    result = {
        "classification": "Measured GPU result",
        "passed": False,
        "status": "running",
        "rank": rank,
        "world_size": distributed.world_size,
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "input_checkpoint_sha256": _hash(args.artifacts / "best.pt"),
        "input_tokenizer_sha256": _hash(args.artifacts / "tokenizer.json"),
        "source_probe_sha256": _hash(Path(__file__)),
        "source_step_sha256": _hash(ROOT / "src/decoderlab/training/step.py"),
    }
    prefetch = None
    original_observer = None
    monitor = None
    try:
        config, saved, tokenizer, checkpoint = load_best_model(args.artifacts, "cpu")
        set_seed(args.seed + rank)
        if args.mode == "quality":
            if distributed.world_size != 1 or not args.hellaswag_path:
                raise ValueError(
                    "Quality probe requires one GPU and local labeled HellaSwag"
                )
            from decoderlab.config import HellaSwagConfig
            from decoderlab.evaluation.hellaswag import HellaSwagEvaluator
            from decoderlab.model import DecoderLab

            model = DecoderLab(config).to(device).eval()
            model.load_state_dict(checkpoint["model"])
            comparisons = []
            with torch.inference_mode():
                for length in (8, config.block_size - 1, config.block_size + 3):
                    tokens = (
                        torch.arange(length, device=device).reshape(1, -1)
                        % config.vocab_size
                    )
                    window = tokens[:, -config.block_size :]
                    cached, _, cache = model(window, use_cache=True)
                    for index in range(5):
                        full, _ = model(tokens[:, -config.block_size :])
                        a, b = cached[:, -1].float(), full[:, -1].float()
                        equal = bool(
                            torch.allclose(
                                a, b, atol=args.logit_atol, rtol=args.logit_rtol
                            )
                        )
                        greedy_equal = bool(torch.equal(a.argmax(-1), b.argmax(-1)))
                        comparisons.append(
                            {
                                "prompt_length": length,
                                "continuation_index": index,
                                "absolute_max": float((a - b).abs().max()),
                                "close": equal,
                                "greedy_equal": greedy_equal,
                            }
                        )
                        next_id = b.argmax(-1, keepdim=True)
                        tokens = torch.cat((tokens, next_id), dim=1)
                        if window.shape[1] + 1 > config.block_size:
                            window = tokens[:, -config.block_size :]
                            cached, _, cache = model(window, use_cache=True)
                        else:
                            cached, _, cache = model(
                                next_id, past_key_values=cache, use_cache=True
                            )
                            window = tokens[:, -config.block_size :]
                evaluator = HellaSwagEvaluator(
                    HellaSwagConfig(
                        enabled=True,
                        path=str(args.hellaswag_path),
                        max_examples=0,
                        batch_size=8,
                    ),
                    tokenizer,
                    config.block_size,
                )
                result["hellaswag"] = evaluator.evaluate(model, device)
                result["hellaswag_sha256"] = evaluator.dataset_sha256
            result.update(
                cached_logits=comparisons,
                inference_dtype="float32",
                passed=all(c["close"] and c["greedy_equal"] for c in comparisons),
            )
        else:
            if args.data is None:
                raise ValueError("Prepared local DATA required; no automatic download")
            import decoderlab.training.step as step_module
            from decoderlab.data.prefetch import BatchPrefetcher
            from decoderlab.training.initialization import create_fresh_context

            saved.tokens_path = str(args.data)
            saved.tokenizer_path = str(args.artifacts / "tokenizer.json")
            saved.out_dir = str(output / "unused-checkpoint-output")
            saved.device = "cuda"
            saved.compile = args.compile_mode != "eager"
            saved.compile_mode = args.compile_mode if saved.compile else "default"
            saved.seed = args.seed
            saved.sampling.seed = args.seed
            # Explicit epoch order ensures the same global sequence stream for strong scaling.
            saved.sampling.strategy = "epoch"
            saved.sampling.shuffle = True
            saved.batch_size, saved.gradient_accumulation_steps = (
                args.microbatch,
                args.accumulation,
            )
            saved.prefetch_batches, saved.preload = args.prefetch, False
            saved.profile_performance = args.detailed_profiler or args.monitoring
            saved.hellaswag.enabled = False
            context = create_fresh_context(config, saved, distributed)
            context.raw_model.load_state_dict(checkpoint["model"])
            result.update(
                model_configuration=vars(config),
                dataset_identity={
                    "train": context.train_ds.identity,
                    "validation": context.val_ds.identity,
                },
                precision="float16 autocast",
                sampling="epoch shuffled",
                optimizer_configuration={
                    "learning_rate": saved.learning_rate,
                    "betas": saved.betas,
                    "weight_decay": saved.weight_decay,
                    "scheduler": vars(saved.lr_scheduler),
                },
            )
            if args.observer == "legacy-control":
                original_observer = step_module.apply_optimizer_step

                def no_observation(optimizer, scaler):
                    scaler.step(optimizer)
                    scaler.update()

                step_module.apply_optimizer_step = no_observation
                result["observer_qualification"] = (
                    "Experimental legacy scaler calls only; no historical source reproduction. Actual updates inferred from optimizer counters outside timing."
                )
            if args.prefetch:
                prefetch = BatchPrefetcher(
                    context.train_ds, args.microbatch, args.prefetch
                )
                context.batch_prefetch = prefetch

            def update():
                loss = step_module.training_step(context)
                context.advance_step()
                return loss

            initialization_started = time.perf_counter()
            for _ in range(args.initialization):
                update()
            torch.cuda.synchronize()
            result["initialization_seconds"] = (
                time.perf_counter() - initialization_started
            )
            optimizer_count(context.optimizer)
            warmup_started = time.perf_counter()
            for _ in range(args.warmup):
                update()
            torch.cuda.synchronize()
            result["warmup_seconds"] = time.perf_counter() - warmup_started
            before = optimizer_count(context.optimizer)
            start_sampler = context.train_ds.state_dict()
            result.update(
                window_start_tokens=context.tokens_seen, sampler_start=start_sampler
            )
            # Start integrated instrumentation only after warmup; it intentionally syncs per attempt.
            if args.monitoring:
                from decoderlab.training.logger import (
                    NullTrainingLogger,
                    TrainingLogger,
                )
                from decoderlab.training.performance import (
                    LiveThroughput,
                    PerformanceTracker,
                )

                saved.throughput_warmup_tokens = 0
                saved.throughput_interval_tokens = (
                    args.steps * context.global_tokens_per_step
                )
                logger = (
                    TrainingLogger(output / "monitoring", profile_performance=True)
                    if rank == 0
                    else NullTrainingLogger()
                )
                monitor = PerformanceTracker(context, logger)
                live = LiveThroughput(warmup_tokens=0, tokens_seen=context.tokens_seen)
                monitor.start_window()
            elif args.detailed_profiler:
                context.profiler.start()
            barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            capture = args.capture in {"nsys", "ncu"}
            cuda_runtime = None
            if capture:
                cuda_runtime = torch.cuda.cudart()
                if cuda_runtime is None:
                    raise RuntimeError("CUDA runtime capture API is unavailable")
                cuda_runtime.cudaProfilerStart()
                barrier()  # All ranks enter capture before any measured attempt.
            trace = None
            if args.capture == "torch":
                trace = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=True,
                )
                trace.__enter__()
            tick = time.perf_counter()
            for index in range(args.steps):
                if args.capture != "none":
                    torch.cuda.nvtx.range_push(f"rank{rank}/measured_attempt_{index}")
                try:
                    loss = update()
                    if monitor:
                        monitor.record_step(context.global_tokens_per_step)
                        logger.maybe_status(
                            context=context,
                            train_tokens=context.tokens_seen
                            + (args.steps - index - 1) * context.global_tokens_per_step,
                            loss=loss,
                            tokens_per_second=live.record_step(
                                context.global_tokens_per_step, context.tokens_seen
                            ),
                        )
                    elif args.detailed_profiler:
                        context.profiler.record_step(context.global_tokens_per_step)
                    if trace:
                        trace.step()
                finally:
                    if args.capture != "none":
                        torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            if monitor:
                monitor.finish()
            elapsed = time.perf_counter() - tick
            if capture:
                barrier()  # No first-rank stop can cut off another rank's measured work.
                assert cuda_runtime is not None
                cuda_runtime.cudaProfilerStop()
            if trace:
                trace.__exit__(None, None, None)
                trace_path = output / f"rank-{rank}-trace.json"
                trace.export_chrome_trace(str(trace_path))
                events = json.loads(trace_path.read_text())["traceEvents"]
                result["torch_trace_cuda_events"] = sum(
                    e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
                    for e in events
                )
                if not result["torch_trace_cuda_events"]:
                    raise ValueError(
                        "PyTorch trace contains no CUDA activities; do not label it a GPU trace"
                    )
            if args.detailed_profiler or args.monitoring:
                from dataclasses import asdict

                result["integrated_profile"] = asdict(
                    context.profiler.final_profile()
                    if monitor
                    else context.profiler.stop()
                )
            after = optimizer_count(context.optimizer)
            applied = after - before
            if not 0 <= applied <= args.steps:
                raise AssertionError("Invalid measured optimizer counter progression")
            result.update(
                window_end_tokens=context.tokens_seen,
                sampler_end=context.train_ds.state_dict(),
                measured_attempts=args.steps,
                tokens=args.steps * context.global_tokens_per_step,
                global_sequences_per_attempt=args.microbatch
                * args.accumulation
                * distributed.world_size,
                measured_seconds=elapsed,
                optimizer_updates_measured=applied,
                skipped_updates_measured=args.steps - applied,
                optimizer_counter_before=before,
                optimizer_counter_after=after,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                measurement_kind="unprofiled"
                if args.capture == "none"
                and not (args.detailed_profiler or args.monitoring)
                else "instrumented",
                monitoring_scope="Phase timers + rank-zero status refresh + one final JSONL performance report; no evaluation/checkpoint"
                if monitor
                else "Phase timers only"
                if args.detailed_profiler
                else "No integrated profiler/logger",
                passed=True,
            )
            if applied == 0 or not bool(torch.isfinite(loss).all()):
                raise ValueError(
                    "No applied measured updates or non-finite final measured loss"
                )
        if not result["passed"]:
            raise AssertionError("Correctness probe failed; retain report")
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="failed", passed=False, error=repr(exc))
        raise
    finally:
        if original_observer is not None:
            step_module.apply_optimizer_step = original_observer
        if prefetch is not None:
            prefetch.close()
        result["total_wall_seconds"] = time.monotonic() - started
        (output / f"rank-{rank}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        destroy_ddp()


if __name__ == "__main__":
    main()
