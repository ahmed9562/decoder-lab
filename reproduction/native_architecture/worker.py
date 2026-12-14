"""Common two-rank training loop for both models; CUDA opt-in is mandatory."""

import argparse
import hashlib
import os
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

from accounting import write_json


def input_bank(rank, rows=256, length=1024):
    import torch

    generator = torch.Generator().manual_seed(2024 + rank)
    return torch.randint(0, 50257, (rows, length + 1), generator=generator)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--implementation",
        choices=(
            "ours",
            "positions",
            "gelu",
            "layernorm",
            "biases",
            "vocabulary",
            "all",
            "external",
        ),
        required=True,
    )
    parser.add_argument("--profile", required=True)
    parser.add_argument("--batch", type=int, choices=(8, 16), required=True)
    parser.add_argument("--accumulation", type=int, choices=(4, 16), required=True)
    parser.add_argument("--mode", choices=("default", "reduce-overhead"), required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("GPU execution required: --run-gpu required")
    if min(args.warmup, args.steps) < 1:
        parser.error("positive work sizes required")
    sys.path.insert(0, str(args.repo / "src"))
    import torch
    import torch.distributed as dist
    from models import make_model
    from torch.nn.parallel import DistributedDataParallel

    if not torch.cuda.is_available() or os.environ.get("DECODERLAB_DDP_CPU") == "1":
        raise RuntimeError("CUDA required; no CPU fallback")
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"rank-{rank}.json"
    report = {
        "rank": rank,
        "status": "starting",
        "phases": [],
        "profile": args.profile,
        "implementation": args.implementation,
        "pid": os.getpid(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "batch": args.batch,
        "accumulation": args.accumulation,
        "compile_mode": args.mode,
        "fullgraph": True,
        "random_weights_not_quality_result": True,
    }
    tokens_per_update = args.batch * args.accumulation * 1024 * 2

    def phase(name, operation):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        row = {"name": name, "status": "running"}
        report["active_phase"] = name
        report["phases"].append(row)
        write_json(path, report)
        started = time.monotonic()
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
            row["seconds"] = time.monotonic() - started
            try:
                free, total = torch.cuda.mem_get_info(device)
                row.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    device_used_bytes=total - free,
                )
            except Exception as exc:  # noqa: BLE001 - Preserve diagnostics after a partially failed CUDA operation.
                row["diagnostic_error"] = str(exc)
            write_json(path, report)

    write_json(path, report)
    try:
        phase(
            "distributed_initialization",
            lambda: dist.init_process_group(backend="nccl", device_id=device),
        )
        if dist.get_world_size() != 2:
            raise ValueError("Exactly two ranks required")
        torch.manual_seed(1337 + rank)
        torch.cuda.manual_seed_all(1337 + rank)
        report["active_phase"] = "model_optimizer_initialization"
        write_json(path, report)
        raw = make_model(args.implementation).to(device)
        report["parameters"] = sum(p.numel() for p in raw.parameters())
        bank = input_bank(rank)
        report["input_sha256"] = hashlib.sha256(bank.numpy().tobytes()).hexdigest()
        report["bank_rows"] = len(bank)
        optimizer = torch.optim.AdamW(
            raw.parameters(),
            lr=6e-4,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
            fused=True,
        )
        scaler = torch.amp.GradScaler("cuda")
        model = DistributedDataParallel(
            torch.compile(raw, mode=args.mode, fullgraph=True),
            device_ids=[local_rank],
            output_device=local_rank,
        )
        position = 0

        def update():
            nonlocal position
            optimizer.zero_grad(set_to_none=True)
            torch.compiler.cudagraph_mark_step_begin()
            for micro in range(args.accumulation):
                indices = torch.arange(position, position + args.batch) % len(bank)
                rows = bank[indices]
                position = (position + args.batch) % len(bank)
                x = rows[:, :-1].contiguous().to(device)
                y = rows[:, 1:].contiguous().to(device)
                sync = (
                    model.no_sync() if micro < args.accumulation - 1 else nullcontext()
                )
                with sync:
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = model(x, y) / args.accumulation
                    scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            previous = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            return loss.detach(), scaler.get_scale() < previous

        phase("first_update_compile_lazy_adam", update)

        def warmup():
            for _ in range(args.warmup):
                update()

        phase("warmup_updates", warmup)
        # Match the measured token sequence across models and compile modes.
        position = 0

        def benchmark():
            torch.cuda.synchronize(device)
            dist.barrier()
            started = time.perf_counter()
            skipped = 0
            for _ in range(args.steps):
                last_loss, overflow = update()
                skipped += int(overflow)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            counters = torch.tensor(
                [elapsed, float(skipped), float(not torch.isfinite(last_loss).item())],
                device=device,
                dtype=torch.float64,
            )
            dist.all_reduce(counters, op=dist.ReduceOp.MAX)
            seconds, skips, invalid = counters.cpu().tolist()
            if invalid:
                raise FloatingPointError("Non-finite final measured loss")
            tokens = tokens_per_update * args.steps
            report["throughput"] = {
                "training": {
                    "steps": args.steps,
                    "global_tokens": tokens,
                    "max_rank_seconds": seconds,
                    "global_tokens_per_second": tokens / seconds,
                    "seconds_per_update": seconds / args.steps,
                    "skipped_updates_max_rank": int(skips),
                    "nominal_6n_mfu_percent": 100
                    * 6
                    * report["parameters"]
                    * tokens
                    / seconds
                    / (2 * 65e12),
                }
            }

        phase("steady_training", benchmark)
        report["status"] = "completed"
    except BaseException as exc:
        report["status"] = (
            "oom" if isinstance(exc, torch.OutOfMemoryError) else "failed"
        )
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        try:
            (args.output / f"rank-{rank}-memory.txt").write_text(
                torch.cuda.memory_summary(device), encoding="utf-8"
            )
        except Exception as diagnostic:  # noqa: BLE001 - Keep the original failure even if the diagnostic fails.
            report["diagnostic_error"] = str(diagnostic)
        raise
    finally:
        write_json(path, report)
        if report["status"] == "completed":
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
