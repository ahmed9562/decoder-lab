"""Kaggle study planner/supervisor. Planning and aggregation require no torch/GPU."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import threading
import time
import zipfile

TODO = "GPU execution required"
CONDITIONS = {
    "eager": (2, 4, "eager", 0, (), "performance"),
    "compiled": (2, 4, "reduce-overhead", 0, (), "baseline"),
    "phase-profiler": (
        2,
        4,
        "reduce-overhead",
        0,
        ("--detailed-profiler",),
        "monitoring",
    ),
    "monitoring": (2, 4, "reduce-overhead", 0, ("--monitoring",), "monitoring"),
    "prefetch8": (2, 4, "reduce-overhead", 8, (), "prefetch"),
    "observer-control": (
        2,
        4,
        "reduce-overhead",
        0,
        ("--observer", "legacy-control"),
        "observer",
    ),
    "single-strong": (1, 8, "reduce-overhead", 0, (), "strong_scaling"),
    "single-weak": (1, 4, "reduce-overhead", 0, (), "weak_scaling"),
}


def build_plan(
    repo,
    artifacts,
    data,
    hella,
    harness,
    output,
    *,
    trials=5,
    warmup=50,
    steps=200,
    order_seed=0x13528F5,
    groups=None,
    ncu_regex=None,
    auto_select_ncu=True,
    job_seconds=1800,
):
    if trials < 1 or warmup < 0 or steps < 1 or job_seconds <= 0:
        raise ValueError("Invalid trial/window/time settings")
    repo, output = Path(repo).resolve(), Path(output).resolve()
    allowed = {
        "performance",
        "monitoring",
        "prefetch",
        "observer",
        "strong_scaling",
        "weak_scaling",
        "quality",
        "harness",
        "nsys",
        "torch_trace",
        "ncu",
    }
    groups = allowed if groups is None else set(groups)
    if not groups or groups - allowed:
        raise ValueError("Select supported study groups")
    jobs = []

    def add(
        name, ranks, extra, kind="benchmark", block=None, condition=None, tool=None
    ):
        path = output / name
        command = [sys.executable]
        if ranks > 1:
            command += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={ranks}",
            ]
        command += [
            str(repo / "reproduction/shared/performance_probe.py"),
            "--run-gpu",
            "--artifacts",
            str(artifacts),
            "--data",
            str(data),
            "--output",
            str(path / "ranks"),
            *map(str, extra),
        ]
        if tool == "nsys":
            command = [
                "nsys",
                "profile",
                "--trace=cuda,nvtx,osrt",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--wait=all",
                "--output",
                str(path / "capture"),
                *command,
            ]
        if tool == "ncu":
            command = [
                "ncu",
                "--target-processes",
                "all",
                "--set",
                "basic",
                "--profile-from-start",
                "off",
                "--graph-profiling",
                "node",
                "--kernel-name-base",
                "demangled",
                "--kernel-name",
                ncu_regex or "__SELECT_FROM_SYSTEMS__",
                "--launch-count",
                "3",
                "--export",
                str(path / "capture"),
                *command,
            ]
        jobs.append(
            {
                "name": name,
                "ranks": ranks,
                "command": command,
                "kind": kind,
                "block": block,
                "condition": condition,
                "tool": tool,
                "timeout_seconds": job_seconds,
                "status": TODO,
                "prerequisite": "Select NCU_KERNEL_REGEX or enable AUTO_SELECT_NCU"
                if tool == "ncu" and not ncu_regex and not auto_select_ncu
                else None,
            }
        )

    rng = random.Random(order_seed)
    train_groups = groups & {c[-1] for c in CONDITIONS.values() if c[-1] != "baseline"}
    for block in range(1, trials + 1):
        selected = [
            name
            for name, spec in CONDITIONS.items()
            if spec[-1] in train_groups or name == "compiled" and train_groups
        ]
        rng.shuffle(selected)
        for name in selected:
            ranks, accumulation, mode, queue, flags, _ = CONDITIONS[name]
            add(
                f"r{block:02d}-{name}",
                ranks,
                [
                    "--compile-mode",
                    mode,
                    "--microbatch",
                    8,
                    "--accumulation",
                    accumulation,
                    "--prefetch",
                    queue,
                    "--initialization",
                    10,
                    "--warmup",
                    warmup,
                    "--steps",
                    steps,
                    "--seed",
                    1337,
                    *flags,
                ],
                block=block,
                condition=name,
            )
    if "quality" in groups:
        add(
            "quality-final",
            1,
            ["--mode", "quality", "--hellaswag-path", hella],
            kind="quality",
        )
    if "harness" in groups:
        path = output / "harness-full"
        jobs.append(
            {
                "name": "harness-full",
                "ranks": 1,
                "kind": "harness",
                "block": None,
                "condition": None,
                "tool": None,
                "timeout_seconds": max(job_seconds, 3600),
                "status": TODO,
                "prerequisite": None,
                "command": [
                    sys.executable,
                    str(repo / "reproduction/correctness/harness_parity.py"),
                    "--run-gpu",
                    "--artifacts",
                    str(artifacts),
                    "--hellaswag-path",
                    str(hella),
                    "--harness-checkout",
                    str(harness),
                    "--max-examples",
                    "10042",
                    "--output",
                    str(path / "ranks"),
                ],
            }
        )
    for group in ("nsys", "torch_trace"):
        if group in groups:
            for mode in ("eager", "reduce-overhead"):
                add(
                    f"{group}-{mode}",
                    2,
                    [
                        "--compile-mode",
                        mode,
                        "--warmup",
                        warmup,
                        "--steps",
                        5,
                        "--capture",
                        "nsys" if group == "nsys" else "torch",
                    ],
                    kind="capture",
                    tool="nsys" if group == "nsys" else None,
                )
    if "ncu" in groups:
        for mode in ("eager", "reduce-overhead"):
            add(
                f"ncu-{mode}",
                1,
                [
                    "--compile-mode",
                    mode,
                    "--warmup",
                    warmup,
                    "--steps",
                    2,
                    "--capture",
                    "ncu",
                ],
                kind="capture",
                tool="ncu",
            )

    # Collect diagnostics while budget remains; keep seeded paired benchmark block order intact.
    def priority(job):
        if job["kind"] == "quality":
            return 0
        if job["tool"] == "nsys":
            return 1
        if job["tool"] == "ncu":
            return 2
        if job["kind"] == "capture":
            return 3
        if job["kind"] == "harness":
            return 4
        return 5

    return sorted(jobs, key=priority)


def reduce_ranks(reports):
    if not reports or not all(r.get("passed") for r in reports):
        raise ValueError("Missing/failed ranks")
    ranks = len(reports)
    if {r["rank"] for r in reports} != set(range(ranks)) or any(
        r["world_size"] != ranks for r in reports
    ):
        raise ValueError("Invalid rank/world-size coverage")
    if "measured_seconds" not in reports[0]:
        return {"passed": True, "quality": reports[0]}
    keys = (
        "tokens",
        "measured_attempts",
        "window_start_tokens",
        "window_end_tokens",
        "dataset_identity",
        "global_sequences_per_attempt",
        "optimizer_updates_measured",
        "skipped_updates_measured",
    )
    for key in keys:
        if any(r[key] != reports[0][key] for r in reports):
            raise ValueError("Rank disagreement: " + key)
    seconds = max(r["measured_seconds"] for r in reports)
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("Positive duration required")
    first = reports[0]

    # World size is a deliberate difference across strong-scaling pairs.
    def sampler(state):
        return {k: v for k, v in state.items() if k != "world_size"}

    identity = hashlib.sha256(
        json.dumps(first["dataset_identity"], sort_keys=True).encode()
    ).hexdigest()
    return {
        "passed": True,
        "ranks": ranks,
        "seconds": seconds,
        "tokens": first["tokens"],
        "tokens_per_second": first["tokens"] / seconds,
        "global_sequences": first["global_sequences_per_attempt"],
        "attempts": first["measured_attempts"],
        "applied": first["optimizer_updates_measured"],
        "skipped": first["skipped_updates_measured"],
        "window_start_tokens": first["window_start_tokens"],
        "window_end_tokens": first["window_end_tokens"],
        "sampler_start": sampler(first["sampler_start"]),
        "sampler_end": sampler(first["sampler_end"]),
        "dataset_identity_sha256": identity,
        "input_checkpoint_sha256": first["input_checkpoint_sha256"],
        "input_tokenizer_sha256": first["input_tokenizer_sha256"],
        "precision": first["precision"],
        "optimizer_configuration": first["optimizer_configuration"],
        "microbatch": first["settings"]["microbatch"],
        "accumulation": first["settings"]["accumulation"],
        "seed": first["settings"]["seed"],
        "source_step_sha256": first["source_step_sha256"],
        "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in reports),
        "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in reports),
    }


def paired_statistics(results):
    """Compute ratios only for comparable completed paired jobs, never captured timings."""
    lookup = {
        (r.get("block"), r.get("condition")): r
        for r in results
        if r.get("kind") == "benchmark" and r.get("status") == "completed"
    }
    comparisons = []
    for block in sorted({k[0] for k in lookup if k[0] is not None}):
        base = lookup.get((block, "compiled"))
        if not base:
            continue
        a = base["aggregate"]
        for condition in (
            "eager",
            "phase-profiler",
            "monitoring",
            "prefetch8",
            "observer-control",
            "single-strong",
            "single-weak",
        ):
            job = lookup.get((block, condition))
            if not job:
                continue
            b = job["aggregate"]
            keys = [
                "dataset_identity_sha256",
                "input_checkpoint_sha256",
                "input_tokenizer_sha256",
                "precision",
                "optimizer_configuration",
                "attempts",
                "applied",
                "skipped",
                "microbatch",
                "seed",
                "source_step_sha256",
            ]
            if condition != "single-weak":
                keys += [
                    "tokens",
                    "window_start_tokens",
                    "window_end_tokens",
                    "sampler_start",
                    "sampler_end",
                ]
            mismatch = [k for k in keys if a[k] != b[k]]
            if a["skipped"] or b["skipped"]:
                mismatch.append("nonzero_measured_skips")
            if a["ranks"] != 2:
                mismatch.append("baseline_requires_two_ranks")
            if condition.startswith("single-") and b["ranks"] != 1:
                mismatch.append("single_requires_one_rank")
            if (
                condition == "single-strong"
                and a["global_sequences"] != b["global_sequences"]
            ):
                mismatch.append("fixed_global_batch")
            if condition == "single-weak" and (
                a["global_sequences"] != 2 * b["global_sequences"]
                or a["tokens"] != 2 * b["tokens"]
                or a["accumulation"] != b["accumulation"]
            ):
                mismatch.append("fixed_per_gpu_work")
            row = {
                "block": block,
                "comparison": condition,
                "comparable": not mismatch,
                "mismatches": mismatch,
            }
            if not mismatch:
                if condition == "single-strong":
                    row.update(
                        speedup=b["seconds"] / a["seconds"],
                        efficiency=(b["seconds"] / a["seconds"]) / 2,
                        definition="Fixed global batch/work: T1/T2; efficiency=speedup/2",
                    )
                elif condition == "single-weak":
                    row.update(
                        throughput_speedup=a["tokens_per_second"]
                        / b["tokens_per_second"],
                        efficiency=b["seconds"] / a["seconds"],
                        definition="Fixed per-GPU work: efficiency=T1/T2",
                    )
                elif condition == "eager":
                    row["compiled_speedup"] = b["seconds"] / a["seconds"]
                else:
                    row["condition_over_baseline_duration"] = (
                        b["seconds"] / a["seconds"]
                    )
            comparisons.append(row)
    summaries = []
    for name in sorted({c["comparison"] for c in comparisons}):
        valid = [c for c in comparisons if c["comparison"] == name and c["comparable"]]
        metrics = {}
        for field in (
            "speedup",
            "efficiency",
            "throughput_speedup",
            "compiled_speedup",
            "condition_over_baseline_duration",
        ):
            vals = [c[field] for c in valid if field in c]
            if vals:
                metrics[field] = {
                    "n": len(vals),
                    "median": statistics.median(vals),
                    "minimum": min(vals),
                    "maximum": max(vals),
                }
        summaries.append(
            {"comparison": name, "valid_pairs": len(valid), "statistics": metrics}
        )
    return {
        "classification": "Measured GPU result" if comparisons else "TODO",
        "pairs": comparisons,
        "summaries": summaries,
        "qualification": "Paired exploratory results; no independent-step confidence intervals or universal efficiency claim",
    }


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for b in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def choose_hotspot(csv_path):
    """Use Systems total kernel duration, excluding NCCL/memory helpers; no guessed filter."""
    rows = list(csv.reader(Path(csv_path).read_text(errors="replace").splitlines()))
    for index, row in enumerate(rows):
        if "Name" not in row or not any(c.startswith("Total Time") for c in row):
            continue
        name_index = row.index("Name")
        time_index = next(i for i, c in enumerate(row) if c.startswith("Total Time"))
        candidates = []
        for values in rows[index + 1 :]:
            if len(values) != len(row):
                continue
            name = values[name_index]
            if any(word in name.lower() for word in ("nccl", "memcpy", "memset")):
                continue
            try:
                duration = float(values[time_index].replace(",", ""))
            except ValueError:
                continue
            candidates.append((duration, name))
        if candidates:
            duration, name = max(candidates)
            return {
                "name": name,
                "total_time_in_report_units": duration,
                "regex": "regex:" + re.escape(name),
                "source_csv": str(csv_path),
            }
    raise ValueError(
        "Could not identify a kernel hotspot in Systems CSV; choose NCU_KERNEL_REGEX explicitly"
    )


def _kill(process):
    if process is None:
        return
    if process.poll() is None:
        try:
            process.kill() if sys.platform == "win32" else os.killpg(
                process.pid, signal.SIGKILL
            )
        except ProcessLookupError:
            pass
    process.wait()


def _host_sample(pgid):
    """Linux RSS sum double-counts shared pages; explicitly not unique resident memory."""
    if sys.platform == "win32":
        raise RuntimeError("Host sampling requires Linux /proc")
    rss = 0
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit():
            continue
        try:
            if os.getpgid(int(folder.name)) != pgid:
                continue
            for line in (folder / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss += int(line.split()[1]) * 1024
        except (OSError, ValueError, ProcessLookupError):
            pass
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, *rest = line.split()
        if key.rstrip(":") in ("MemAvailable", "Cached", "Buffers"):
            memory[key.rstrip(":")] = int(rest[0]) * 1024
    return {
        "time_unix": time.time(),
        "process_group_rss_sum_bytes": rss,
        "host_memory_bytes": memory,
    }


def run_study(
    plan,
    repo,
    artifacts,
    data,
    hella,
    harness,
    output,
    *,
    run_gpu=False,
    total_seconds=28800,
    only_jobs=None,
):
    if not run_gpu:
        raise PermissionError(TODO + ": set RUN_GPU=True")
    if os.name != "posix":
        raise RuntimeError("Linux/Kaggle process-group supervisor required")
    if total_seconds <= 0 or not plan:
        raise ValueError("Positive budget/nonempty plan required")
    repo, artifacts, data, output = (
        Path(p).resolve() for p in (repo, artifacts, data, output)
    )
    for protected in (
        repo,
        artifacts,
        data,
        Path(hella).resolve(),
        Path(harness).resolve(),
    ):
        if (
            output == protected
            or output in protected.parents
            or protected in output.parents
        ):
            raise ValueError("Output overlaps input")
    if output.exists():
        raise FileExistsError("Select a fresh study output")
    if not (data / "train").is_dir() or not (data / "validation").is_dir():
        raise FileNotFoundError("DATA must contain prepared train/validation splits")
    if (
        any(j["kind"] in ("quality", "harness") for j in plan)
        and not Path(hella).is_file()
    ):
        raise FileNotFoundError(hella)
    for name in ("best.pt", "config.yaml", "tokenizer.json"):
        if not (artifacts / name).is_file():
            raise FileNotFoundError(artifacts / name)
    # Query in a disposable process: the notebook/supervisor must not retain GPU contexts.
    preflight_code = "import json,torch; print(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,available=torch.cuda.is_available(),gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])))"
    gpu_environment = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", preflight_code], text=True, timeout=60
        )
    )
    if not gpu_environment["available"] or len(gpu_environment["gpus"]) < max(
        j["ranks"] for j in plan
    ):
        raise RuntimeError("Select two CUDA GPUs for complete study")
    sys.path.insert(0, str(repo))
    # No installation/download. A supplied checkout path also makes child imports explicit.
    if any(j["kind"] == "harness" for j in plan):
        if not (Path(harness) / "lm_eval").is_dir():
            raise FileNotFoundError("HARNESS must contain lm_eval")
        if subprocess.check_output(
            ["git", "-C", str(harness), "status", "--porcelain"], text=True
        ).strip():
            raise ValueError("Use clean pinned HARNESS")
        harness_commit = subprocess.check_output(
            ["git", "-C", str(harness), "rev-parse", "HEAD"], text=True
        ).strip()
    else:
        harness_commit = None
    output.mkdir(parents=True)
    started = time.monotonic()
    inputs = {p.name: _hash(p) for p in artifacts.iterdir() if p.is_file()}
    tools = {name: shutil.which(name) for name in ("nsys", "ncu", "nvidia-smi")}
    versions = {}
    for name in ("nsys", "ncu"):
        if tools[name]:
            try:
                versions[name] = subprocess.check_output(
                    [tools[name], "--version"],
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=15,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                versions[name] = repr(exc)
    manifest = {
        "classification": "Measured GPU result",
        "review_status": "Capture interpretation and comparison checks pending",
        "environment": dict(python=sys.version, **gpu_environment),
        "source_sha256": {
            str(p.relative_to(repo)): _hash(p)
            for base in ("src", "scripts", "reproduction")
            for p in (repo / base).rglob("*.py")
        },
        "input_sha256": inputs,
        "hellaswag_sha256": _hash(hella) if Path(hella).is_file() else None,
        "harness_commit": harness_commit,
        "tools": tools,
        "tool_versions": versions,
        "plan": plan,
        "results": [],
        "budget_seconds": total_seconds,
        "telemetry_qualification": "nvidia-smi samples and summed process-group RSS; shared pages may be double counted; OS cache not controlled",
    }
    manifest["dependency_versions"] = {}
    for package in (
        "numpy",
        "PyYAML",
        "tokenizers",
        "datasets",
        "lm_eval",
        "triton",
        "matplotlib",
        "transformers",
        "accelerate",
        "peft",
    ):
        try:
            manifest["dependency_versions"][package] = importlib.metadata.version(
                package
            )
        except importlib.metadata.PackageNotFoundError:
            manifest["dependency_versions"][package] = None

    def save():
        (output / "study_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        (output / "comparisons.json").write_text(
            json.dumps(paired_statistics(manifest["results"]), indent=2),
            encoding="utf-8",
        )

    save()
    telemetry = None
    telemetry_log = (output / "gpu_telemetry.csv").open("w")
    if tools["nvidia-smi"]:
        try:
            telemetry = subprocess.Popen(
                [
                    tools["nvidia-smi"],
                    "--query-gpu=timestamp,index,uuid,name,driver_version,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory",
                    "--format=csv",
                    "-l",
                    "2",
                ],
                stdout=telemetry_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            manifest["telemetry_error"] = repr(exc)
    env = os.environ.copy()
    env.pop("DECODERLAB_DDP_CPU", None)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(repo / "src"),
            str(repo),
            str(Path(harness).resolve()),
            env.get("PYTHONPATH", ""),
        ]
    )
    try:
        for job in plan:
            result = {
                k: job[k] for k in ("name", "block", "condition", "kind", "ranks")
            }
            manifest["results"].append(result)
            reason = None
            if only_jobs is not None and job["name"] not in only_jobs:
                reason = "Not selected in ONLY_JOBS"
            elif job["prerequisite"]:
                reason = job["prerequisite"]
            elif job["tool"] and not tools[job["tool"]]:
                reason = f"Tool unavailable: {job['tool']}"
            remaining = total_seconds - (time.monotonic() - started)
            if remaining <= 0:
                reason = "Aggregate budget exhausted"
            if reason:
                result.update(status="not_run", reason=reason, result=TODO)
                save()
                print(job["name"], reason, flush=True)
                continue
            command = list(job["command"])
            if job["tool"] == "ncu" and "__SELECT_FROM_SYSTEMS__" in command:
                mode = job["name"].removeprefix("ncu-")
                try:
                    hotspot = choose_hotspot(output / f"nsys-{mode}/kernel_summary.csv")
                    command[command.index("__SELECT_FROM_SYSTEMS__")] = hotspot["regex"]
                    result["selected_hotspot"] = hotspot
                except (ValueError, OSError) as exc:
                    result.update(status="not_run", reason=str(exc), result=TODO)
                    save()
                    print(job["name"], str(exc), flush=True)
                    continue
            folder = output / job["name"]
            folder.mkdir()
            local_env = env.copy()
            if job["ranks"] == 1 and job["kind"] == "benchmark":
                visible = env.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
                if len(visible) >= 2:
                    local_env["CUDA_VISIBLE_DEVICES"] = visible[(job["block"] - 1) % 2]
                result["single_gpu_visible_device"] = local_env.get(
                    "CUDA_VISIBLE_DEVICES", "runtime default"
                )
            local_env.update(
                TORCHINDUCTOR_CACHE_DIR=str(folder / "compiler_cache"),
                TRITON_CACHE_DIR=str(folder / "triton_cache"),
            )
            result.update(
                status="running", command=command, time_unix_start=time.time()
            )
            save()
            print(
                "Running",
                job["name"],
                f"(hard cap {min(job['timeout_seconds'], remaining):.0f}s)",
                flush=True,
            )
            process = None
            stop = threading.Event()

            def sample(folder=folder, stop=stop, process_id=None):
                with (folder / "host_samples.jsonl").open("w") as f:
                    while not stop.wait(2):
                        try:
                            f.write(json.dumps(_host_sample(process_id)) + "\n")
                            f.flush()
                        except OSError:
                            pass

            with (folder / "console.log").open("w", encoding="utf-8") as log:
                sampler = None
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=repo,
                        env=local_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    sampler = threading.Thread(
                        target=sample, kwargs={"process_id": process.pid}, daemon=True
                    )
                    sampler.start()
                    result["returncode"] = process.wait(
                        timeout=min(job["timeout_seconds"], remaining)
                    )
                    result["status"] = (
                        "completed" if result["returncode"] == 0 else "failed"
                    )
                except subprocess.TimeoutExpired:
                    result["status"] = "timeout"
                except KeyboardInterrupt:
                    result["status"] = "interrupted"
                    save()
                    raise
                except OSError as exc:
                    result.update(status="failed", error=repr(exc))
                finally:
                    stop.set()
                    _kill(process)
                    if sampler:
                        sampler.join(timeout=5)
            result.update(time_unix_end=time.time())
            text = (folder / "console.log").read_text(errors="replace")
            if "ERR_NVGPUCTRPERM" in text:
                result.update(
                    status="blocked_permission",
                    reason="GPU performance-counter access denied; do not alter host security settings",
                )
            if result["status"] == "completed":
                try:
                    if job["kind"] == "harness":
                        parity = json.loads((folder / "ranks/parity.json").read_text())
                        if not parity["short_comparable_passed"]:
                            raise ValueError("Comparable harness choices failed")
                        result["parity_summary"] = {
                            k: v for k, v in parity.items() if k != "comparisons"
                        }
                    else:
                        reports = [
                            json.loads((folder / f"ranks/rank-{rank}.json").read_text())
                            for rank in range(job["ranks"])
                        ]
                        result["aggregate"] = reduce_ranks(reports)
                    if job["tool"]:
                        suffix = ".nsys-rep" if job["tool"] == "nsys" else ".ncu-rep"
                        captures = [
                            p for p in folder.glob("*" + suffix) if p.stat().st_size > 0
                        ]
                        if not captures or "No kernels were profiled" in text:
                            raise ValueError(
                                "No usable capture; inspect tool diagnostics/filter/permissions"
                            )
                        result["captures"] = [
                            {
                                "file": p.relative_to(output).as_posix(),
                                "bytes": p.stat().st_size,
                                "sha256": _hash(p),
                            }
                            for p in captures
                        ]
                        result["capture_review"] = (
                            "File exists, timeline/kernel coverage must be inspected; not automatically certified"
                        )
                        if job["tool"] == "nsys":
                            try:
                                stats = subprocess.run(
                                    [
                                        tools["nsys"],
                                        "stats",
                                        "--report",
                                        "cuda_gpu_kern_sum",
                                        "--format",
                                        "csv",
                                        str(captures[0]),
                                    ],
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT,
                                    text=True,
                                    timeout=min(
                                        120,
                                        max(
                                            1,
                                            total_seconds
                                            - (time.monotonic() - started),
                                        ),
                                    ),
                                    check=False,
                                )
                                (folder / "kernel_summary.csv").write_text(
                                    stats.stdout, encoding="utf-8"
                                )
                                result["stats_returncode"] = stats.returncode
                                if stats.returncode != 0:
                                    result["stats_warning"] = (
                                        "Automatic NCU selection unavailable; inspect stats output"
                                    )
                            except (OSError, subprocess.SubprocessError) as exc:
                                result["stats_warning"] = repr(exc)
                except (ValueError, KeyError, OSError) as exc:
                    result.update(status="failed", report_error=repr(exc))
            save()
            print(job["name"], result["status"], flush=True)
    finally:
        _kill(telemetry)
        telemetry_log.close()
        manifest["input_sha256_after"] = {
            p.name: _hash(p) for p in artifacts.iterdir() if p.is_file()
        }
        manifest["original_bundle_unchanged"] = manifest["input_sha256_after"] == inputs
        manifest["wall_seconds"] = time.monotonic() - started
        save()
    return manifest


def archive_study(output, *, include_profiles=True, max_file_bytes=512 * 1024 * 1024):
    output = Path(output).resolve()
    target = output.parent / (output.name + "-reports.zip")
    excluded = []
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            relative = p.relative_to(output)
            if any(
                part
                in {
                    "compiler_cache",
                    "triton_cache",
                    "dataset_cache",
                    "checkpoint",
                    ".artifacts",
                    "__pycache__",
                }
                for part in relative.parts
            ):
                continue
            profile = p.suffix in {".nsys-rep", ".ncu-rep"}
            if profile and not include_profiles or p.stat().st_size > max_file_bytes:
                excluded.append(
                    {
                        "path": relative.as_posix(),
                        "bytes": p.stat().st_size,
                        "reason": "Oversize or profiles disabled; retained on disk for separate download",
                    }
                )
                continue
            if p.name == "tokenizer.json" or p.suffix not in {
                ".json",
                ".jsonl",
                ".csv",
                ".log",
                ".txt",
                ".png",
                ".svg",
                ".nsys-rep",
                ".ncu-rep",
            }:
                continue
            z.write(p, relative)
        z.writestr("archive_exclusions.json", json.dumps(excluded, indent=2))
    return target


def plot_results(output):
    """Plot completed observations only. Optional matplotlib, no new model execution."""
    output = Path(output)
    manifest = json.loads((output / "study_manifest.json").read_text())
    comparisons = paired_statistics(manifest["results"])
    completed = [
        r
        for r in manifest["results"]
        if r.get("kind") == "benchmark" and r.get("status") == "completed"
    ]
    if not completed:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    conditions = ["eager", "compiled", "single-strong", "single-weak"]
    for i, name in enumerate(conditions):
        vals = [
            r["aggregate"]["tokens_per_second"] / 1000
            for r in completed
            if r["condition"] == name
        ]
        axes[0].scatter([i] * len(vals), vals, label=name)
    axes[0].set(
        xticks=range(4),
        xticklabels=["2GPU eager", "2GPU compiled", "1GPU strong", "1GPU weak"],
        ylabel="Global tokens/s (thousands)",
        title="Unprofiled trial measurements",
    )
    for name, label in [("single-strong", "Strong"), ("single-weak", "Weak")]:
        rows = [
            r
            for r in comparisons["pairs"]
            if r["comparison"] == name and r["comparable"]
        ]
        axes[1].scatter(
            [r["block"] for r in rows],
            [100 * r["efficiency"] for r in rows],
            label=label,
        )
    axes[1].axhline(100, color="gray", linestyle="--", linewidth=1)
    axes[1].set(
        xlabel="Paired block", ylabel="Scaling efficiency (%)", title="One to two GPUs"
    )
    axes[1].legend()
    names = ["phase-profiler", "monitoring", "prefetch8", "observer-control"]
    for i, name in enumerate(names):
        rows = [
            r
            for r in comparisons["pairs"]
            if r["comparison"] == name and r["comparable"]
        ]
        axes[2].scatter(
            [i] * len(rows),
            [100 * (r["condition_over_baseline_duration"] - 1) for r in rows],
        )
    axes[2].axhline(0, color="gray", linewidth=1)
    axes[2].set(
        xticks=range(4),
        xticklabels=names,
        ylabel="Duration change vs compiled baseline (%)",
        title="Instrumentation / prefetch controls",
    )
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(alpha=0.2)
    fig.suptitle("GPU performance/scaling study — completed comparable pairs only")
    fig.text(
        0.04,
        0.015,
        "Strong: fixed global work; weak: fixed work per GPU. Captures are excluded. Few paired trials are exploratory; inspect skips, cache and telemetry.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    target = output / "study-summary.png"
    fig.savefig(target, dpi=170)
    plt.close(fig)
    return target
