"""Plan, run and summarize the HellaSwag efficiency study."""

import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from support import stop_process, telemetry


def configurations():
    return [
        {"configuration": name, "mode": mode, "batch_size": batch, "chunk_size": 0}
        for name, mode, batch in (
            ("baseline", "baseline", 4),
            ("positions", "selected", 4),
            ("cross-b16", "both", 16),
            ("bucketed-b16", "bucketed", 16),
            ("bucketed-b128", "bucketed", 128),
        )
    ]


def plan(
    repo,
    checkpoint,
    data,
    output,
    *,
    repetitions=3,
    examples=0,
    ranks=2,
    total_seconds=14400,
    train_data=None,
):
    if (
        repetitions not in (2, 3, 4)
        or examples != 0
        or ranks not in (1, 2)
        or total_seconds < 2400
    ):
        raise ValueError(
            "Use 2-4 repeats, full file (examples=0), 1/2 ranks and >=2400 seconds"
        )
    settings = {
        "repo": str(Path(repo).resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "data": str(Path(data).resolve()),
        "output": str(Path(output).resolve()),
        "repetitions": repetitions,
        "examples": examples,
        "ranks": ranks,
        "total_seconds": total_seconds,
        "final_reserve_seconds": 0,
        "train_data": str(Path(train_data).resolve()) if train_data else None,
        "seed": 42,
        "dtype": "float32",
        "compile": False,
        "selection_speed_tolerance": 0.03,
        "likelihood_atol": 0.001,
    }
    jobs = [
        {
            "id": "correctness",
            "category": "correctness",
            "cap_seconds": 900,
            "purpose": "Original full-logit correctness reference plus padded/overflow/bucketing gates",
            "gate_examples": 16,
            "reference_examples": examples,
            "ranks": ranks,
        }
    ]
    variants = configurations()
    for repeat in range(1, repetitions + 1):
        order = variants if repeat % 2 else list(reversed(variants))
        for config in order:
            jobs.append(
                {
                    "id": f"r{repeat:02d}-{config['configuration']}",
                    "category": "screen",
                    "repeat": repeat,
                    **config,
                    "examples": examples,
                    "warmup_local_examples": 8,
                    "timed_passes": 1,
                    "ranks": ranks,
                    "cap_seconds": 600,
                    "purpose": "Complete labeled file; timing/memory and every-choice parity; OOM retained",
                }
            )
    if train_data:
        if ranks != 2:
            raise ValueError("Integration cycle requires two GPUs")
        for repeat in range(1, 3):
            order = variants if repeat % 2 else list(reversed(variants))
            for config in order:
                jobs.append(
                    {
                        "id": f"cycle{repeat:02d}-{config['configuration']}",
                        "category": "integration",
                        "repeat": repeat,
                        **config,
                        "ranks": ranks,
                        "cap_seconds": 1200,
                        "purpose": "Disposable B8/accum4 configured training, FP32 loss B4x40, full HellaSwag, return to training; no checkpoint writes; OOM retained",
                    }
                )
    return {"settings": settings, "jobs": jobs}


def describe(value):
    print(json.dumps(value, indent=2), flush=True)
    print(
        "All top-level jobs use fresh process groups; shared fixed subset and checkpoint.",
        flush=True,
    )
    print(
        "Baseline is frozen full logits B4; positions B4; unbucketed/bucketed B16; bucketed B128. Integration is a experimental evaluator adapter, separate from supported integration.",
        flush=True,
    )
    print(
        "All optimized variants project scored positions; no chunking or allocator tuning. Sorting is timed. No downloads.",
        flush=True,
    )
    print(
        "Publication reports every variant and its memory tradeoff; no cross-allocation ratio multiplication.",
        flush=True,
    )
    print(
        "All evaluation jobs cover the full file. Optional integration jobs run every variant twice; no winning-candidate-only selection.",
        flush=True,
    )
    print(
        "Aggregate budget:",
        value["settings"]["total_seconds"],
        "seconds; reserve",
        value["settings"]["final_reserve_seconds"],
        "for confirmation.",
        flush=True,
    )
    print(
        "Sum of hard caps (not a runtime estimate):",
        sum(j["cap_seconds"] for j in value["jobs"]),
        flush=True,
    )


def reports(directory, ranks):
    rows = []
    for rank in range(ranks):
        path = Path(directory) / f"rank-{rank}.json"
        if path.exists():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if (
                    isinstance(value, dict)
                    and value.get("rank") == rank
                    and isinstance(value.get("status"), str)
                ):
                    rows.append(value)
            except (OSError, ValueError):
                continue
    return rows


def summarize(output):
    output = Path(output)
    manifest = output / "manifest.json"
    if not manifest.exists():
        return {}
    root = json.loads(manifest.read_text(encoding="utf-8"))
    settings = root["plan"]["settings"]
    rows, failures = [], []
    for record in root["jobs"]:
        if record.get("status") != "completed":
            failures.append({"id": record["id"], "status": record["status"]})
            continue
        ranks = reports(output / record["id"], settings["ranks"])
        if len(ranks) != settings["ranks"] or not all(
            r["status"] == "completed" for r in ranks
        ):
            failures.append({"id": record["id"], "status": record["status"]})
            continue
        report = ranks[0]
        if "measurement" not in report:
            continue
        job, measure = report["job"], report["measurement"]
        if not all(
            r["measurement"] == measure and r["artifacts"] == report["artifacts"]
            for r in ranks
        ):
            failures.append({"id": record["id"], "status": "rank_disagreement"})
            continue
        rows.append(
            {
                "id": job["id"],
                "category": job["category"],
                "configuration": job["configuration"],
                "repeat": job.get("repeat", 0),
                "mode": job["mode"],
                "batch_size": job["batch_size"],
                "chunk_size": job["chunk_size"],
                **measure,
                "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in ranks),
                "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in ranks),
                "parity_passed": all(
                    r.get("parity", {}).get("passed", False) for r in ranks
                ),
                "input_fingerprint": report["input_fingerprint"],
                "artifact_fingerprint": hashlib.sha256(
                    json.dumps(report["artifacts"], sort_keys=True).encode()
                ).hexdigest(),
            }
        )
    if rows:
        with (output / "measurements.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summaries = []
    for config in configurations():
        group = [
            r
            for r in rows
            if r["category"] == "screen"
            and r["configuration"] == config["configuration"]
            and r["parity_passed"]
        ]
        if (
            len(group) != settings["repetitions"]
            or len({r["input_fingerprint"] for r in group}) != 1
            or len({r["artifact_fingerprint"] for r in group}) != 1
        ):
            continue
        summaries.append(
            {
                **config,
                "valid_repeats": len(group),
                "median_seconds": statistics.median(r["seconds"] for r in group),
                "min_seconds": min(r["seconds"] for r in group),
                "max_seconds": max(r["seconds"] for r in group),
                "median_examples_per_second": statistics.median(
                    r["examples_per_second"] for r in group
                ),
                "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in group),
                "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in group),
            }
        )

    def relative(config, reference):
        observed = {
            r["repeat"]: r
            for r in rows
            if r["category"] == "screen"
            and r["configuration"] == config
            and r["parity_passed"]
        }
        controls = {
            r["repeat"]: r
            for r in rows
            if r["category"] == "screen"
            and r["configuration"] == reference
            and r["parity_passed"]
        }
        values = [
            controls[repeat]["seconds"] / row["seconds"]
            for repeat, row in observed.items()
            if repeat in controls
            and row["input_fingerprint"] == controls[repeat]["input_fingerprint"]
            and row["artifact_fingerprint"] == controls[repeat]["artifact_fingerprint"]
        ]
        return (
            statistics.median(values)
            if len(values) == settings["repetitions"]
            else None
        )

    for case in summaries:
        case["median_paired_speedup_vs_baseline"] = relative(
            case["configuration"], "baseline"
        )
        case["median_paired_speedup_vs_positions"] = relative(
            case["configuration"], "positions"
        )
        if case["mode"] == "bucketed" and case["batch_size"] == 16:
            case["median_paired_speedup_vs_unbucketed"] = relative(
                case["configuration"],
                "cross-b16",
            )
    gate = reports(output / "correctness", settings["ranks"])
    passed = len(gate) == settings["ranks"] and all(
        r["status"] == "completed" for r in gate
    )
    selected = None
    if passed and summaries:
        fastest = min(s["median_seconds"] for s in summaries)
        eligible = [
            s
            for s in summaries
            if s["median_seconds"]
            <= fastest * (1 + settings["selection_speed_tolerance"])
        ]
        selected = min(
            eligible, key=lambda s: (s["peak_allocated_bytes"], s["median_seconds"])
        )
    result = {
        "correctness_gate_passed": passed,
        "screening": summaries,
        "selected": selected,
        "failures_or_incomplete": failures,
        "scope": "Repeated full-file standalone measurements; integration cycles are fresh random-model diagnostics, not quality results.",
    }
    result["integration"] = integration_summary(output, root, settings["ranks"])
    write_json(output / "summary.json", result)
    return result


def run(value, *, run_gpu=False):
    if not run_gpu:
        return {"status": "dry_plan", "plan": value}
    settings = value["settings"]
    expected = plan(
        settings["repo"],
        settings["checkpoint"],
        settings["data"],
        settings["output"],
        repetitions=settings["repetitions"],
        examples=settings["examples"],
        ranks=settings["ranks"],
        total_seconds=settings["total_seconds"],
        train_data=settings["train_data"],
    )
    if value != expected:
        raise ValueError("Settings changed; regenerate the plan")
    output = Path(settings["output"])
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    for key in (
        ("checkpoint", "data", "repo", "train_data")
        if settings["train_data"]
        else ("checkpoint", "data", "repo")
    ):
        path = Path(settings[key])
        if not path.exists():
            raise FileNotFoundError(path)
        if output == path or path in output.parents or output in path.parents:
            raise ValueError("Output overlaps a source input")
    output.mkdir(parents=True)
    manifest = {
        "status": "running",
        "plan": value,
        "jobs": [],
        "source_sha256": {
            str(p.relative_to(Path(settings["repo"]))): sha256(p)
            for p in sorted((Path(settings["repo"]) / "src/decoderlab").rglob("*.py"))
        },
        "experiment_sha256": {
            p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")
        },
    }
    started = time.monotonic()
    try:
        for template in value["jobs"]:
            job = dict(template)
            remaining = settings["total_seconds"] - (time.monotonic() - started)
            skip = None
            if (
                job["category"] == "screen"
                and remaining <= settings["final_reserve_seconds"]
            ):
                skip = "aggregate_budget_reserved_for_confirmation"
            if job["category"] == "full":
                summary = summarize(output)
                if summary.get("selected") is None:
                    skip = "no_repeated_parity_valid_candidate"
                elif job["role"] == "selected":
                    previous = reports(output / "full-baseline", settings["ranks"])
                    if len(previous) != settings["ranks"] or not all(
                        r["status"] == "completed" for r in previous
                    ):
                        skip = "full_reference_unavailable"
                    else:
                        chosen = summary["selected"]
                        job.update(
                            {
                                key: chosen[key]
                                for key in (
                                    "configuration",
                                    "mode",
                                    "batch_size",
                                    "chunk_size",
                                )
                            }
                        )
                        print(
                            "Resolved full-file candidate:",
                            json.dumps(job, indent=2),
                            flush=True,
                        )
            if job["category"] != "correctness":
                gate = reports(output / "correctness", settings["ranks"])
                if len(gate) != settings["ranks"] or not all(
                    r["status"] == "completed" for r in gate
                ):
                    skip = "correctness_reference_unavailable"
            if remaining <= 1:
                skip = "aggregate_budget_exhausted"
            record = {"id": job["id"], "status": skip or "running"}
            manifest["jobs"].append(record)
            write_json(output / "manifest.json", manifest)
            if skip:
                print(job["id"], skip, flush=True)
                continue
            directory = output / job["id"]
            directory.mkdir()
            write_json(directory / "request.json", {"settings": settings, "job": job})
            command = [sys.executable, "-u"]
            if settings["ranks"] > 1:
                command += [
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={settings['ranks']}",
                ]
            command += [
                str(Path(__file__).with_name("worker.py")),
                "--run-gpu",
                "--request",
                str(directory / "request.json"),
            ]
            record["command"] = command
            reserve = (
                settings["final_reserve_seconds"] if job["category"] == "screen" else 0
            )
            cap = max(1, min(job["cap_seconds"], remaining - reserve))
            print("Running", job["id"], "cap", round(cap), "seconds", flush=True)
            stop = threading.Event()
            thread = threading.Thread(
                target=telemetry, args=(directory / "device.csv", stop), daemon=True
            )
            thread.start()
            process = None
            launched = time.monotonic()
            try:
                with (directory / "console.log").open("w", encoding="utf-8") as log:
                    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
                    env.pop("DECODERLAB_DDP_CPU", None)
                    process = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=os.name == "posix",
                    )
                    while True:
                        left = cap - (time.monotonic() - launched)
                        if left <= 0:
                            raise subprocess.TimeoutExpired(command, cap)
                        try:
                            record["exit_code"] = process.wait(timeout=min(30, left))
                            break
                        except subprocess.TimeoutExpired:
                            print(
                                job["id"],
                                "running",
                                round(time.monotonic() - launched),
                                "seconds",
                                flush=True,
                            )
                rank_reports = reports(directory, settings["ranks"])
                record["status"] = (
                    "completed"
                    if record["exit_code"] == 0
                    and len(rank_reports) == settings["ranks"]
                    and all(r["status"] == "completed" for r in rank_reports)
                    else "oom"
                    if any(r["status"] == "oom" for r in rank_reports)
                    else "failed"
                )
            except subprocess.TimeoutExpired:
                record["status"] = "timeout"
            finally:
                if process is not None:
                    stop_process(process)
                stop.set()
                thread.join(timeout=7)
                record["elapsed_seconds"] = time.monotonic() - launched
                write_json(output / "manifest.json", manifest)
                summarize(output)
            print(job["id"], record["status"], flush=True)
        manifest["status"] = (
            "completed"
            if all(r["status"] == "completed" for r in manifest["jobs"])
            else "completed_with_failures_or_skips"
        )
    except BaseException as exc:
        manifest.update(
            status="interrupted_or_failed", error=f"{type(exc).__name__}: {exc}"
        )
        raise
    finally:
        write_json(output / "manifest.json", manifest)
        summarize(output)
    return manifest


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive(output):
    output = Path(output)
    target = output.with_name(output.name + "-reports.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(output))
    return target


def integration_summary(output, root, ranks):
    rows = []
    for entry in root["jobs"]:
        records = reports(Path(output) / entry["id"], ranks)
        if not records or records[0].get("job", {}).get("category") != "integration":
            continue
        for rank_record in records:
            for phase in rank_record.get("phases", []):
                rows.append(
                    {
                        "id": entry["id"],
                        "rank": rank_record["rank"],
                        "status": rank_record["status"],
                        "phase": phase["name"],
                        "phase_status": phase["status"],
                        "seconds": phase.get("seconds"),
                        "peak_allocated_bytes": phase.get("peak_allocated_bytes"),
                        "peak_reserved_bytes": phase.get("peak_reserved_bytes"),
                        "after": phase.get("after", {}),
                    }
                )
    write_json(Path(output) / "integration.json", rows)
    return {
        "phase_records": len(rows),
        "export": "integration.json",
        "scope": "Two repeat fresh-model cycles per variant. No quality claim, no checkpoint IO. Analyze HellaSwag phase max-rank duration separately from compile/startup.",
    }
