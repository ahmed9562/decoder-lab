"""Focused GPU asymmetry study. Planning/reporting is CPU-only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import json
import os
import random
import statistics
import subprocess
import time

TODO = "GPU execution required"


def plan(repetitions=3, seed=0x13528F7):
    if repetitions < 3:
        raise ValueError("At least three repetitions required")
    rng, jobs = random.Random(seed), []
    for block in range(1, repetitions + 1):
        conditions = ["gpu0", "gpu1", "ddp"]
        rng.shuffle(conditions)
        jobs += [
            {
                "name": f"b{block:02d}-{c}",
                "block": block,
                "condition": c,
                "phase": "baseline",
                "visible": {"gpu0": [0], "gpu1": [1], "ddp": [0, 1]}[c],
                "resident": False,
            }
            for c in conditions
        ]
    for block in range(1, repetitions + 1):
        conditions = ["resident0", "resident1", "ddp-swapped"]
        rng.shuffle(conditions)
        jobs += [
            {
                "name": f"d{block:02d}-{c}",
                "block": block,
                "condition": c,
                "phase": "diagnostic",
                "visible": {"resident0": [0], "resident1": [1], "ddp-swapped": [1, 0]}[
                    c
                ],
                "resident": c.startswith("resident"),
            }
            for c in conditions
        ]
    jobs += [
        {
            "name": c,
            "block": 0,
            "condition": c,
            "phase": "diagnostic",
            "visible": visible,
            "resident": False,
        }
        for c, visible in [("trace-normal", [0, 1]), ("trace-swapped", [1, 0])]
    ]
    return jobs


def imbalance(results, threshold=0.05):
    """Require complete three-or-more pairs, a median gap and consistent direction."""
    pairs = []
    for block in sorted({r["block"] for r in results if r["phase"] == "baseline"}):
        by = {
            r["condition"]: r
            for r in results
            if r["block"] == block
            and r["phase"] == "baseline"
            and r.get("status") == "completed"
        }
        if not {"gpu0", "gpu1"} <= by.keys():
            continue
        keys = (
            "dataset_identity_sha256",
            "input_checkpoint_sha256",
            "input_tokenizer_sha256",
            "precision",
            "optimizer_configuration",
            "attempts",
            "applied",
            "skipped",
            "microbatch",
            "accumulation",
            "seed",
            "source_step_sha256",
            "tokens",
            "sampler_start",
            "sampler_end",
        )
        if any(by["gpu0"]["aggregate"][k] != by["gpu1"]["aggregate"][k] for k in keys):
            return {
                "trigger": False,
                "inconclusive": True,
                "reason": "Single-GPU pair identity/work mismatch",
                "ratios": pairs,
            }
        p0, p1 = (by[c]["aggregate"]["tokens_per_second"] for c in ("gpu0", "gpu1"))
        pairs.append(p1 / p0)
    if len(pairs) < 3:
        return {
            "trigger": False,
            "inconclusive": True,
            "reason": "Fewer than three complete single-GPU pairs",
            "ratios": pairs,
        }
    ratio = statistics.median(pairs)
    direction = sum(r > 1 for r in pairs) if ratio >= 1 else sum(r < 1 for r in pairs)
    gap = max(ratio, 1 / ratio) - 1
    return {
        "trigger": gap >= threshold and direction >= len(pairs) - 1,
        "inconclusive": False,
        "median_gpu1_over_gpu0": ratio,
        "median_gap": gap,
        "consistent_blocks": direction,
        "threshold": threshold,
        "ratios": pairs,
        "qualification": "Predeclared exploratory gate, not a significance test or causal diagnosis",
    }


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(
    repo,
    artifacts,
    data,
    output,
    *,
    run_gpu=False,
    repetitions=3,
    seed=0x13528F7,
    warmup=50,
    steps=100,
    job_seconds=1200,
    total_seconds=14400,
    threshold=0.05,
    force_diagnostics=False,
):
    jobs = plan(repetitions, seed)
    if not run_gpu:
        return {"classification": "TODO", "result": TODO, "jobs": jobs}
    if os.name != "posix":
        raise RuntimeError("Run GPU experiments on Linux/Kaggle only")
    if (
        min(steps, job_seconds, total_seconds) < 1
        or warmup < 0
        or not 0 < threshold < 1
    ):
        raise ValueError("Invalid measurement/budget settings")
    repo, artifacts, data, output = (
        Path(p).resolve() for p in (repo, artifacts, data, output)
    )
    for protected in (repo, artifacts, data):
        if (
            output == protected
            or output in protected.parents
            or protected in output.parents
        ):
            raise ValueError("Output overlaps source or input artifacts/data")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    if not all((data / s).is_dir() for s in ("train", "validation")):
        raise FileNotFoundError("Prepared train/validation data required")
    for name in ("best.pt", "config.yaml", "tokenizer.json"):
        if not (artifacts / name).is_file():
            raise FileNotFoundError(name)
    inventory = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,driver_version,memory.total,power.limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    lines = [line.split(",") for line in inventory.strip().splitlines()]
    if len(lines) != 2:
        raise RuntimeError("Select exactly two Kaggle GPUs")
    devices = [
        {"index": int(r[0]), "uuid": r[1].strip(), "name": r[2].strip()} for r in lines
    ]
    # Select UUIDs explicitly so physical identity is unambiguous even with inherited visibility masks.
    preflight_env = os.environ.copy()
    preflight_env["CUDA_VISIBLE_DEVICES"] = ",".join(d["uuid"] for d in devices)
    probe = "import torch,json; print(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,count=torch.cuda.device_count(),names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])))"
    environment = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", probe], env=preflight_env, text=True, timeout=60
        )
    )
    if environment["count"] != 2:
        raise RuntimeError("Both inventoried devices must be available to CUDA")
    output.mkdir(parents=True)
    from reproduction.performance.performance_study import _kill, reduce_ranks

    inputs = {p.name: file_hash(p) for p in artifacts.iterdir() if p.is_file()}
    manifest = {
        "classification": "Measured GPU result",
        "inventory": inventory,
        "devices": devices,
        "environment": environment,
        "settings": {
            "repetitions": repetitions,
            "seed": seed,
            "warmup": warmup,
            "steps": steps,
            "threshold": threshold,
            "job_seconds": job_seconds,
            "total_seconds": total_seconds,
            "force_diagnostics": force_diagnostics,
        },
        "source_sha256": {
            str(p.relative_to(repo)): file_hash(p)
            for base in ("src", "scripts", "reproduction")
            for p in (repo / base).rglob("*.py")
        },
        "input_sha256": inputs,
        "plan": jobs,
        "results": [],
        "interpretation": "Diagnostics suggest paths to investigate, not proof of hardware or implementation causation. Fresh allocation cannot establish the cause on expired hardware.",
    }

    def save():
        manifest["gate"] = imbalance(manifest["results"], threshold)
        (output / "balance_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    started = time.monotonic()
    try:
        for job in jobs:
            result = dict(job)
            manifest["results"].append(result)
            remaining = total_seconds - (time.monotonic() - started)
            reason = None
            if (
                job["phase"] == "diagnostic"
                and not force_diagnostics
                and not imbalance(manifest["results"], threshold)["trigger"]
            ):
                reason = "Diagnostic gate not met; inspect gate for incomplete data versus no consistent gap"
            if remaining <= 0:
                reason = "Aggregate budget exhausted"
            if reason:
                result.update(status="not_run", reason=reason, result=TODO)
                save()
                continue
            folder = output / job["name"]
            folder.mkdir()
            ranks = len(job["visible"])
            measured_steps = 5 if job["condition"].startswith("trace-") else steps
            command = [sys.executable]
            if ranks == 2:
                command += [
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=2",
                ]
            command += [
                str(repo / "reproduction/gpu_balance/gpu_balance_worker.py"),
                "--run-gpu",
                "--artifacts",
                str(artifacts),
                "--data",
                str(data),
                "--output",
                str(folder / "ranks"),
                "--compile-mode",
                "reduce-overhead",
                "--microbatch",
                "8",
                "--accumulation",
                "4",
                "--initialization",
                "10",
                "--warmup",
                str(warmup),
                "--steps",
                str(measured_steps),
                "--seed",
                "1337",
            ]
            if job["condition"].startswith("trace-"):
                command += ["--capture", "torch"]
            env = os.environ.copy()
            env.pop("DECODERLAB_DDP_CPU", None)
            env.update(
                CUDA_VISIBLE_DEVICES=",".join(
                    devices[i]["uuid"] for i in job["visible"]
                ),
                DECODERLAB_RESIDENT_BATCHES="4" if job["resident"] else "0",
                PYTHONPATH=os.pathsep.join(
                    [
                        str(repo / "src"),
                        str(repo),
                        env.get("PYTHONPATH", ""),
                    ]
                ),
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                PYTHONUNBUFFERED="1",
                PYTHONDONTWRITEBYTECODE="1",
                TORCHINDUCTOR_CACHE_DIR=str(folder / "compiler_cache"),
                TRITON_CACHE_DIR=str(folder / "triton_cache"),
            )
            result.update(
                command=command,
                visible_uuids=env["CUDA_VISIBLE_DEVICES"],
                status="running",
                start_unix=time.time(),
            )
            save()
            print(
                "Running",
                job["name"],
                f"(cap {min(job_seconds, remaining):.0f}s)",
                flush=True,
            )
            process = telemetry = None
            with (
                (folder / "console.log").open("w") as log,
                (folder / "telemetry.csv").open("w") as tele,
            ):
                try:
                    telemetry = subprocess.Popen(
                        [
                            "nvidia-smi",
                            "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory",
                            "--format=csv",
                            "-l",
                            "1",
                        ],
                        stdout=tele,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    process = subprocess.Popen(
                        command,
                        env=env,
                        cwd=repo,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    result["returncode"] = process.wait(
                        timeout=min(job_seconds, remaining)
                    )
                    if result["returncode"] != 0:
                        raise RuntimeError("Worker failed; inspect console.log")
                    reports = [
                        json.loads((folder / f"ranks/rank-{rank}.json").read_text())
                        for rank in range(ranks)
                    ]
                    aggregate = reduce_ranks(reports)
                    if aggregate["skipped"] or aggregate["applied"] != measured_steps:
                        raise ValueError("Skipped/missing measured optimizer updates")
                    if job["resident"]:
                        lines = (folder / "console.log").read_text().splitlines()
                        records = [
                            json.loads(line.split("RESIDENT_DIAGNOSTIC ", 1)[1])
                            for line in lines
                            if line.startswith("RESIDENT_DIAGNOSTIC ")
                        ]
                        if len(records) != 1:
                            raise ValueError("Missing resident batch identity")
                        result["resident_batch_identity"] = records[0]
                    result.update(status="completed", aggregate=aggregate)
                except subprocess.TimeoutExpired:
                    result.update(status="timeout", result=TODO)
                except KeyboardInterrupt:
                    result["status"] = "interrupted"
                    save()
                    raise
                except (ValueError, RuntimeError, OSError, KeyError) as exc:
                    result.update(status="failed", error=repr(exc))
                finally:
                    _kill(process)
                    _kill(telemetry)
                    result["end_unix"] = time.time()
            save()
            print(job["name"], result["status"], flush=True)
    finally:
        manifest["input_sha256_after"] = {
            p.name: file_hash(p) for p in artifacts.iterdir() if p.is_file()
        }
        manifest["original_bundle_unchanged"] = inputs == manifest["input_sha256_after"]
        manifest["wall_seconds"] = time.monotonic() - started
        save()
    return manifest


def summarize(manifest):
    rows = []
    for condition in ("gpu0", "gpu1", "ddp", "resident0", "resident1", "ddp-swapped"):
        jobs = [
            r
            for r in manifest.get("results", [])
            if r["condition"] == condition and r.get("status") == "completed"
        ]
        values = [r["aggregate"]["tokens_per_second"] for r in jobs]
        rows.append(
            {
                "condition": condition,
                "n": len(values),
                "median_tokens_per_second": statistics.median(values)
                if values
                else None,
                "range": [min(values), max(values)] if values else None,
            }
        )
    resident = {
        r.get("resident_batch_identity", {}).get("token_bytes_sha256")
        for r in manifest.get("results", [])
        if r.get("resident") and r.get("status") == "completed"
    }
    return {
        "classification": manifest["classification"],
        "throughput": rows,
        "gate": manifest.get("gate"),
        "resident_batches_match": len(resident) == 1 if resident else None,
        "note": "DDP has twice the global tokens per attempt; compare throughput, not raw attempt duration. Resident replay is diagnostic only. Rank swap changes process/device mapping; it does not isolate every rank-dependent path.",
    }
