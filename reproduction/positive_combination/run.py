"""Fresh-process architecture ablation; failures do not block independent cases."""

import csv
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from accounting import write_json

VARIANTS = ("ours", "positive", "all", "external")


def plan(repo, output, *, repetitions=4, target_tokens=4194304, cap_seconds=1200):
    if (
        repetitions not in (2, 4)
        or target_tokens < 524288
        or target_tokens % 524288
        or cap_seconds < 1
    ):
        raise ValueError("Use 2/4 repeats, positive cap and tokens divisible by 524288")
    settings = {
        "repo": str(Path(repo).resolve()),
        "output": str(Path(output).resolve()),
        "repetitions": repetitions,
        "target_tokens": target_tokens,
        "cap_seconds": cap_seconds,
        "ranks": 2,
    }
    jobs = []
    for repeat in range(1, repetitions + 1):
        order = (
            ("ours", "positive", "external", "all"),
            ("positive", "all", "ours", "external"),
            ("all", "external", "positive", "ours"),
            ("external", "ours", "all", "positive"),
        )[repeat - 1]
        for variant in order:
            jobs.append(
                {
                    "id": f"r{repeat:02d}-native-{variant}",
                    "profile": "native",
                    "implementation": variant,
                    "batch": 16,
                    "accumulation": 16,
                    "mode": "default",
                    "warmup": 4,
                    "steps": target_tokens // 524288,
                    "global_tokens_per_update": 524288,
                    "timed_global_tokens": target_tokens,
                    "ranks": [0, 1],
                    "hard_cap_seconds": cap_seconds,
                    "prerequisite": "two T4s, bundled source; independent fresh process",
                    "phases": [
                        "initialization",
                        "first compiled update",
                        "4 warmups",
                        "timed updates",
                    ],
                    "inputs": "fixed per-rank CPU bank, IDs <50257; random model weights",
                    "outputs": "rank JSON, log, telemetry, throughput CSV; no checkpoint",
                }
            )
    return {"settings": settings, "jobs": jobs}


def describe(value):
    print(json.dumps(value, indent=2), flush=True)
    print(
        "All jobs independent. FP16 AMP, fused AdamW, clipping, DDP, fullgraph=True.",
        flush=True,
    )
    print(
        "Fresh native architecture replacements, NOT padded/copied weight emulations.",
        flush=True,
    )
    print(
        "Sum of hard caps (not runtime estimate):",
        sum(j["hard_cap_seconds"] for j in value["jobs"]),
        flush=True,
    )


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=15)


def telemetry(path, stop):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "unix_time",
                "index",
                "uuid",
                "memory_used_mib",
                "memory_total_mib",
                "utilization_gpu_percent",
                "sm_clock_mhz",
            ]
        )
        while not stop.is_set():
            try:
                sample = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,clocks.sm",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if sample.returncode == 0:
                    for row in csv.reader(sample.stdout.splitlines()):
                        writer.writerow([time.time(), *[item.strip() for item in row]])
                    stream.flush()
            except (OSError, subprocess.TimeoutExpired):
                pass
            stop.wait(1)


def rank_reports(directory):
    """Snapshot JSON names share the rank prefix but are not worker reports."""
    records = []
    for path in sorted(Path(directory).glob("rank-*.json")):
        match = re.fullmatch(r"rank-([0-9]+)\.json", path.name)
        if match is None:
            continue
        rank = int(match[1])
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(record, dict)
                or record.get("rank") != rank
                or not isinstance(record.get("status"), str)
                or not isinstance(record.get("phases"), list)
                or not all(
                    isinstance(phase, dict) and "name" in phase and "status" in phase
                    for phase in record["phases"]
                )
            ):
                raise ValueError("Invalid worker report schema")
        except (OSError, ValueError) as exc:
            record = {
                "rank": rank,
                "status": "unreadable_report",
                "phases": [],
                "report_error": f"{path.name}: {exc}",
            }
        records.append(record)
    return records


def summarize(output):
    rows = []
    for directory, record in (
        (case_dir, rank_record)
        for case_dir in sorted(Path(output).glob("r*-*"))
        if case_dir.is_dir()
        for rank_record in rank_reports(case_dir)
    ):
        for phase in record["phases"]:
            after = phase.get("after", {})
            inventory = after.get("inventory", {})
            row = {
                "case": directory.name,
                "rank": record["rank"],
                "phase": phase["name"],
                "status": phase["status"],
                "peak_allocated_bytes": phase.get("peak_allocated_bytes"),
                "peak_reserved_bytes": phase.get("peak_reserved_bytes"),
                "after_allocated_bytes": after.get("allocated_bytes"),
                "after_device_used_bytes": after.get("device_used_bytes"),
                "known_after_storage_bytes": inventory.get(
                    "unique_owned_storage_bytes"
                ),
                "unattributed_after_allocated_bytes": after.get(
                    "allocated_minus_known_storage_bytes"
                ),
            }
            for category in (
                "parameters",
                "model_buffers",
                "gradients",
                "adam_moments",
                "optimizer_other",
            ):
                row[category + "_after_bytes"] = (
                    inventory.get("categories", {})
                    .get(category, {})
                    .get("storage_bytes", 0)
                )
            rows.append(row)
    if rows:
        with (Path(output) / "phase_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summarize_throughput(output)
    return rows


def summarize_throughput(output):
    rows = []
    pairs = []
    for directory in sorted(Path(output).glob("r*-*")):
        if not directory.is_dir():
            continue
        ranks = rank_reports(directory)
        if len(ranks) != 2 or not all(r["status"] == "completed" for r in ranks):
            continue
        metrics = [r.get("throughput", {}).get("training") for r in ranks]
        if not all(metrics) or metrics[0] != metrics[1]:
            continue
        rows.append(
            {
                "job": directory.name,
                "profile": ranks[0]["profile"],
                "implementation": ranks[0]["implementation"],
                **metrics[0],
            }
        )
    for repeat in sorted({r["job"].split("-")[0] for r in rows}):
        matched = {
            r["implementation"]: r
            for r in rows
            if r["job"].startswith(repeat + "-") and r["skipped_updates_max_rank"] == 0
        }
        if "ours" not in matched:
            continue
        for variant, row in matched.items():
            left = rank_reports(Path(output) / matched["ours"]["job"])
            right = rank_reports(Path(output) / row["job"])
            if len(left) == len(right) == 2 and all(
                a.get("input_sha256") is not None
                and a.get("input_sha256") == b.get("input_sha256")
                for a, b in zip(left, right, strict=True)
            ):
                pairs.append(
                    {
                        "repeat": repeat,
                        "variant": variant,
                        "variant_over_ours": row["global_tokens_per_second"]
                        / matched["ours"]["global_tokens_per_second"],
                    }
                )
    if rows:
        with (Path(output) / "throughput.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for variant in VARIANTS:
        ratios = [p["variant_over_ours"] for p in pairs if p["variant"] == variant]
        summary[variant] = {
            "valid_pairs": len(ratios),
            "median_ratio": statistics.median(ratios) if ratios else None,
            "min_ratio": min(ratios) if ratios else None,
            "max_ratio": max(ratios) if ratios else None,
        }
    write_json(Path(output) / "paired_throughput.json", pairs)
    write_json(Path(output) / "throughput_summary.json", summary)
    comparisons = {}
    for reference in ("ours", "all", "external"):
        ratios = []
        for repeat in sorted({p["repeat"] for p in pairs}):
            matched = {
                p["variant"]: p["variant_over_ours"]
                for p in pairs
                if p["repeat"] == repeat
            }
            if "positive" in matched and reference in matched:
                ratios.append(
                    {
                        "repeat": repeat,
                        "ratio": matched["positive"] / matched[reference],
                    }
                )
        values = [row["ratio"] for row in ratios]
        comparisons["positive_over_" + reference] = {
            "repeats": ratios,
            "median_ratio": statistics.median(values) if values else None,
            "min_ratio": min(values) if values else None,
            "max_ratio": max(values) if values else None,
        }
    write_json(Path(output) / "combination_comparisons.json", comparisons)
    return rows


def wait_with_progress(
    process, directory, job_id, timeout, *, poll_seconds=2, heartbeat_seconds=30
):
    """Emit phase changes/heartbeats from the notebook thread, not subprocess pipes."""
    started = time.monotonic()
    last_message = started
    previous = None
    while True:
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(job_id, timeout)
        try:
            return process.wait(timeout=min(poll_seconds, remaining))
        except subprocess.TimeoutExpired:
            states = tuple(
                (
                    record["rank"],
                    record.get("active_phase", "initializing"),
                    record["status"],
                )
                for record in rank_reports(directory)
            )
            now = time.monotonic()
            if states != previous or now - last_message >= heartbeat_seconds:
                detail = "; ".join(
                    f"rank {rank}: {phase} ({status})" for rank, phase, status in states
                )
                print(
                    f"{job_id} | {now - started:.0f}s | {detail or 'waiting for worker reports; see console.log'}",
                    flush=True,
                )
                previous = states
                last_message = now


def run(value, *, run_gpu=False):
    print(f"Direct comparison: RUN_GPU={run_gpu}", flush=True)
    if not run_gpu:
        print(
            "Dry plan only; no GPU jobs launched. Set RUN_GPU=True and rerun the plan cell to execute.",
            flush=True,
        )
        return {"status": "dry_plan", "plan": value}
    settings = value["settings"]
    expected = plan(
        settings["repo"],
        settings["output"],
        repetitions=settings["repetitions"],
        target_tokens=settings["target_tokens"],
        cap_seconds=settings["cap_seconds"],
    )
    if expected != value:
        raise ValueError("Plan was modified; rerun configuration/plan cell")
    output = Path(settings["output"])
    if output.exists():
        raise ValueError(
            "Choose a fresh output; existing results are never overwritten"
        )
    for key in ("repo",):
        source = Path(settings[key])
        if not source.exists():
            raise ValueError(f"Missing local {key}: {source}")
        if source == output or source in output.parents or output in source.parents:
            raise ValueError("Output must not overlap source inputs")
    output.mkdir(parents=True)
    print("Checking source/input fingerprints; output:", output, flush=True)
    fingerprints = {}
    sources = sorted((Path(settings["repo"]) / "src/decoderlab").rglob("*.py"))
    sources += sorted(Path(__file__).parent.glob("*.py"))
    sources += [Path(__file__).with_name("EXTERNAL_SOURCE.json")]
    for source in sources:
        fingerprints[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    result = {
        "status": "running",
        "plan": value,
        "source_sha256": fingerprints,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "jobs": [],
    }
    manifest = output / "manifest.json"
    write_json(manifest, result)
    print("Preflight complete; launching", len(value["jobs"]), "jobs", flush=True)
    try:
        for job in value["jobs"]:
            directory = output / job["id"]
            directory.mkdir()
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={settings['ranks']}",
                str(Path(__file__).with_name("worker.py")),
                "--run-gpu",
            ]
            for key in ("repo",):
                command += ["--" + key, settings[key]]
                command += [
                    "--output",
                    str(directory),
                    "--implementation",
                    job["implementation"],
                    "--profile",
                    job["profile"],
                    "--batch",
                    str(job["batch"]),
                    "--accumulation",
                    str(job["accumulation"]),
                    "--mode",
                    job["mode"],
                    "--warmup",
                    str(job["warmup"]),
                    "--steps",
                    str(job["steps"]),
                ]
            row = {"id": job["id"], "status": "running", "command": command}
            result["jobs"].append(row)
            write_json(manifest, result)
            print(
                "Running",
                job["id"],
                "cap",
                job["hard_cap_seconds"],
                "seconds",
                flush=True,
            )
            stop = threading.Event()
            thread = threading.Thread(
                target=telemetry, args=(directory / "device.csv", stop), daemon=True
            )
            thread.start()
            process = None
            started = time.monotonic()
            try:
                env = os.environ.copy()
                env.pop("DECODERLAB_DDP_CPU", None)
                env["PYTHONUNBUFFERED"] = "1"
                with (directory / "console.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=os.name == "posix",
                    )
                    code = wait_with_progress(
                        process, directory, job["id"], job["hard_cap_seconds"]
                    )
                row["exit_code"] = code
                ranks = rank_reports(directory)
                row["rank_report_errors"] = [
                    rank["report_error"] for rank in ranks if "report_error" in rank
                ]
                row["status"] = (
                    "completed"
                    if code == 0
                    and len(ranks) == settings["ranks"]
                    and all(rank["status"] == "completed" for rank in ranks)
                    else "oom"
                    if any(rank["status"] == "oom" for rank in ranks)
                    else "failed"
                )
            except subprocess.TimeoutExpired:
                row["status"] = "timeout"
            finally:
                if process is not None:
                    stop_process(process)
                stop.set()
                thread.join(timeout=7)
                row["seconds"] = time.monotonic() - started
                write_json(manifest, result)
                summarize(output)
            print(job["id"], row["status"], flush=True)
        result["status"] = (
            "completed"
            if all(row["status"] == "completed" for row in result["jobs"])
            else "completed_with_failures"
        )
    except BaseException as exc:
        result["status"] = "interrupted_or_orchestration_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(manifest, result)
        summarize(output)
    return result


def archive(output):
    """Exclude disposable model weights; retain diagnostic snapshots and partial logs."""
    output = Path(output)
    target = output.with_name(output.name + "-reports.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        if output.exists():
            for path in sorted(output.rglob("*")):
                if (
                    path.is_file()
                    and "disposable-checkpoints" not in path.relative_to(output).parts
                ):
                    bundle.write(path, path.relative_to(output))
    return target
