"""Paired full-cycle throughput diagnostic with independent FP32 B4 evaluation."""

import argparse
import os
import pickle
import sys
import threading
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from accounting import snapshot_details, tensor_inventory, write_json
from protocol import EVALUATION_BATCH, EVALUATION_BATCHES, evaluate_loss


def rss():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    for name in ("repo", "config", "tokenizer", "data", "hellaswag", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--hellaswag-batch", type=int, default=4)
    parser.add_argument("--batch", type=int, choices=(8, 16), required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--history-entries", type=int, default=0)
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("GPU execution required: --run-gpu required")
    if min(args.warmup, args.steps) < 1 or args.history_entries != 0:
        parser.error("work sizes must be positive")
    sys.path.insert(0, str(args.repo.resolve() / "src"))
    import torch

    from decoderlab.config import load_config
    from decoderlab.data.prefetch import BatchPrefetcher
    from decoderlab.runtime.distributed import initialize_ddp
    from decoderlab.training.initialization import create_fresh_context
    from decoderlab.training.step import training_step

    if os.environ.get("DECODERLAB_DDP_CPU") == "1" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU substitution")
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / f"rank-{rank}.json"
    context = None
    prefetch = None
    report = {
        "status": "starting",
        "rank": rank,
        "local_rank": local_rank,
        "pid": os.getpid(),
        "batch": args.batch,
        "phases": [],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "device_total_bytes": torch.cuda.get_device_properties(device).total_memory,
        "measurement_scope": "Fresh random model; actual configured data and full evaluators. No quality claim.",
    }

    def persist():
        write_json(report_path, report)

    def boundary():
        stats = torch.cuda.memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        inventory = tensor_inventory(context, device)
        allocated = torch.cuda.memory_allocated(device)
        return {
            "allocated_bytes": allocated,
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "device_free_bytes": free,
            "device_total_bytes": total,
            "device_used_bytes": total - free,
            "process_rss_bytes": rss(),
            "inactive_split_bytes": stats.get("inactive_split_bytes.all.current"),
            "allocation_retries": stats.get("num_alloc_retries"),
            "allocator_ooms": stats.get("num_ooms"),
            "inventory": inventory,
            "allocated_minus_known_storage_bytes": allocated
            - inventory["unique_owned_storage_bytes"],
        }

    def snapshot(label):
        if args.history_entries == 0:
            return
        try:
            path = args.output / f"rank-{rank}-{label}.pickle"
            data = torch.cuda.memory._snapshot()
            with path.open("wb") as stream:
                pickle.dump(data, stream)
            details = snapshot_details(data)
            write_json(path.with_suffix(".json"), details)
            report.setdefault("snapshots", []).append(
                {
                    "label": label,
                    "path": path.name,
                    "pools": details["pools"],
                }
            )
        except Exception as exc:  # noqa: BLE001 - Preserve any diagnostic failure without replacing the workload error.
            report.setdefault("diagnostic_errors", []).append(
                f"snapshot {label}: {exc}"
            )

    def phase(label, operation, capture=False):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        row = {"name": label, "status": "running", "before": boundary()}
        report["phases"].append(row)
        report["active_phase"] = label
        persist()
        print(f"rank={rank} phase={label} started", flush=True)
        samples = [rss()]
        stop = threading.Event()

        def sampler():
            while not stop.wait(0.05):
                samples.append(rss())

        thread = threading.Thread(target=sampler, daemon=True)
        thread.start()
        started = time.monotonic()
        row["started_unix"] = time.time()
        try:
            operation()
            torch.cuda.synchronize(device)
            row["status"] = "completed"
        except BaseException as exc:
            row["status"] = (
                "oom" if isinstance(exc, torch.OutOfMemoryError) else "failed"
            )
            row["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            stop.set()
            thread.join(timeout=2)
            row["seconds"] = time.monotonic() - started
            row["ended_unix"] = time.time()
            row["sampled_peak_process_rss_bytes"] = max(
                (s for s in samples if s is not None), default=None
            )
            try:
                row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                row["after"] = boundary()
                (args.output / f"rank-{rank}-{label}-summary.txt").write_text(
                    torch.cuda.memory_summary(device), encoding="utf-8"
                )
            except Exception as exc:  # noqa: BLE001 - CUDA may be partially failed; retain all obtainable counters.
                row["diagnostic_error"] = str(exc)
            if capture or row["status"] != "completed":
                snapshot(label)
            persist()
            print(f"rank={rank} phase={label} {row['status']}", flush=True)

    persist()
    try:
        report["allocation_history"] = "disabled for throughput measurement"
        report["initial"] = boundary()
        contexts = []
        phase(
            "distributed_initialization",
            lambda: contexts.append(initialize_ddp(backend="nccl")),
        )
        distributed = contexts[0]
        gpt, train, _ = load_config(args.config)
        if gpt is None or train is None:
            raise ValueError("Training YAML required")
        if (
            gpt.block_size != 1024
            or train.batch_size != 8
            or train.gradient_accumulation_steps != 4
        ):
            raise ValueError(
                "Expected historical T1024/B8/accum4 baseline; inspect config before changing protocol"
            )
        train.batch_size = args.batch
        train.gradient_accumulation_steps = 32 // args.batch
        train.tokenizer_path = str(args.tokenizer.resolve())
        train.tokens_path = str(args.data.resolve())
        train.device = "cuda"
        train.out_dir = str(args.output / "disposable-checkpoints")
        train.hellaswag.path = str(args.hellaswag.resolve())
        train.hellaswag.batch_size = args.hellaswag_batch
        if not train.hellaswag.enabled or train.hellaswag.max_examples != 0:
            raise ValueError("Full enabled HellaSwag required; no silent subset")
        if train.profile_performance:
            raise ValueError(
                "Disable phase profiler in input config; this diagnostic measures memory independently"
            )
        report["training_config"] = asdict(train)
        report["model_config"] = asdict(gpt)
        report["global_tokens_per_update"] = (
            args.batch
            * train.gradient_accumulation_steps
            * gpt.block_size
            * distributed.world_size
        )

        def initialize():
            nonlocal context, prefetch
            context = create_fresh_context(gpt, train, distributed)
            report["effective_model_config"] = asdict(context.gpt_config)
            raw_storages = {
                p.untyped_storage().data_ptr() for p in context.raw_model.parameters()
            }
            wrapped_storages = {
                p.untyped_storage().data_ptr() for p in context.model.parameters()
            }
            report["model_weight_sharing"] = {
                "raw_model_type": type(context.raw_model).__name__,
                "training_wrapper_type": type(context.model).__name__,
                "raw_unique_parameter_storages": len(raw_storages),
                "wrapped_unique_parameter_storages": len(wrapped_storages),
                "same_parameter_storage_set": raw_storages == wrapped_storages,
            }
            if train.prefetch_batches:
                prefetch = BatchPrefetcher(
                    context.train_ds, train.batch_size, train.prefetch_batches
                )
                context.batch_prefetch = prefetch

        phase("model_data_optimizer_initialization", initialize)
        assert context is not None
        actual_context = context

        def updates(count):
            for _ in range(count):
                training_step(actual_context)
                actual_context.advance_step()

        phase("first_update_compile_lazy_adam", lambda: updates(1), capture=True)
        phase("warmup_updates", lambda: updates(args.warmup))

        def benchmark(window):
            torch.cuda.synchronize(device)
            torch.distributed.barrier()
            started = time.perf_counter()
            skips = 0
            for _ in range(args.steps):
                training_step(actual_context)
                skips += int(actual_context.last_update_applied is False)
                actual_context.advance_step()
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
            counters = torch.tensor(
                [seconds, float(skips)], dtype=torch.float64, device=device
            )
            torch.distributed.all_reduce(counters, op=torch.distributed.ReduceOp.MAX)
            slowest, skipped = counters.cpu().tolist()
            tokens = args.steps * actual_context.global_tokens_per_step
            report.setdefault("throughput", {})[window] = {
                "steps": args.steps,
                "global_tokens": tokens,
                "max_rank_seconds": slowest,
                "global_tokens_per_second": tokens / slowest,
                "seconds_per_update": slowest / args.steps,
                "skipped_updates_max_rank": int(skipped),
                "nominal_6n_mfu_percent": 100
                * 6
                * actual_context.raw_model.num_parameters()
                * tokens
                / slowest
                / (2 * 65e12),
            }

        phase("steady_training", lambda: benchmark("before_evaluation"))

        # These calls use the same evaluators and precision as the real loop.
        def validate():
            losses = evaluate_loss(actual_context)
            report["evaluation_protocol"] = {
                "batch_size": EVALUATION_BATCH,
                "batches_per_split": EVALUATION_BATCHES,
                "sequences_per_split_per_rank": 160,
                "precision": "FP32",
            }
            actual_context.update_best_val_loss(losses["val"])
            report["random_weight_losses_not_quality_results"] = losses

        phase("train_and_validation_loss", validate, capture=True)
        evaluator = actual_context.hellaswag
        assert evaluator is not None

        def benchmark_hellaswag():
            report["random_weight_hellaswag_not_quality_results"] = evaluator.evaluate(
                actual_context.raw_model,
                actual_context.device,
                rank=distributed.rank,
                world_size=distributed.world_size,
            )

        phase("full_hellaswag", benchmark_hellaswag, capture=True)
        phase("training_after_evaluation", lambda: benchmark("after_evaluation"))
        report["full_cycle_phase_seconds"] = sum(
            row["seconds"] for row in report["phases"]
        )
        report["status"] = "completed"
    except BaseException as exc:
        report["status"] = (
            "oom" if isinstance(exc, torch.OutOfMemoryError) else "failed"
        )
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        snapshot("failure")
        persist()
        raise
    finally:
        if prefetch is not None:
            prefetch.close()
        persist()
        # No teardown barrier: a failed peer must not prevent writing diagnostics.


if __name__ == "__main__":
    main()
