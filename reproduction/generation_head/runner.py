"""Fresh-process cache and EOS study; GPU execution requires explicit opt-in."""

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


def plan(repo, checkpoint, output, *, repetitions=3):
    if repetitions not in (2, 3, 4):
        raise ValueError("Use 2, 3 or 4 repetitions")
    jobs = [
        {
            "id": "correctness",
            "category": "correctness",
            "prompt_lengths": [32, 256, 768, 1020],
            "new_tokens": 8,
            "atol": 0.0001,
            "rtol": 0.0001,
            "cap_seconds": 900,
            "purpose": "original versus optimized logits and generation, cache on/off; boundary rebuild",
        }
    ]
    for repeat in range(1, repetitions + 1):
        for length in (32, 256, 768) if repeat % 2 else (768, 256, 32):
            for cache in (False, True) if repeat % 2 else (True, False):
                for implementation in (
                    ("baseline", "optimized")
                    if repeat % 2
                    else ("optimized", "baseline")
                ):
                    jobs.append(
                        {
                            "id": f"r{repeat}-t{length}-cache{int(cache)}-{implementation}",
                            "category": "benchmark",
                            "repeat": repeat,
                            "implementation": implementation,
                            "prompt_length": length,
                            "use_cache": cache,
                            "new_tokens": 32,
                            "warmup": 1,
                            "timed_trials": 3,
                            "cap_seconds": 600,
                            "purpose": "public generate timing and memory; separate prefill/decode probe",
                        }
                    )
    return {
        "repo": str(Path(repo).resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "output": str(Path(output).resolve()),
        "repetitions": repetitions,
        "device": "cuda:0",
        "dtype": "float32",
        "compile": False,
        "seed": 42,
        "inputs": "local final best.pt and matching sidecars; bundled frozen original model",
        "outputs": "per-job JSON/logs/telemetry; benchmarks.csv, summary.json, reports ZIP",
        "jobs": jobs,
    }


def describe(value):
    print(json.dumps(value, indent=2), flush=True)
    print(
        "One GPU, batch1 FP32, no autocast/compilation/training/EOS stopping.",
        flush=True,
    )
    print(
        "Each timed call generates 32 tokens after one warmup; three calls per fresh process.",
        flush=True,
    )
    print(
        "Original/optimized pairs use identical weights and prompts. No historical timings pooled.",
        flush=True,
    )
    print(
        "Default: 37 jobs. Failures are retained; independent jobs continue.",
        flush=True,
    )
    print(
        "Sum of caps (not runtime estimate):",
        sum(j["cap_seconds"] for j in value["jobs"]),
        flush=True,
    )


def summarize(output):
    output = Path(output)
    rows = []
    for path in sorted(output.glob("r*-*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("status") != "completed":
            continue
        job, trials = report["job"], report["trials"]
        rows.append(
            {
                "id": job["id"],
                "repeat": job["repeat"],
                "prompt_length": job["prompt_length"],
                "use_cache": job["use_cache"],
                "implementation": job["implementation"],
                "prompt_sha256": report["prompt_sha256"],
                "artifact_fingerprint": hashlib.sha256(
                    json.dumps(report["artifacts"], sort_keys=True).encode()
                ).hexdigest(),
                "output_sha256": hashlib.sha256(
                    json.dumps(trials[0]["generated_ids"]).encode()
                ).hexdigest(),
                "repeatable": all(
                    t["generated_ids"] == trials[0]["generated_ids"] for t in trials
                ),
                "seconds": statistics.median(t["seconds"] for t in trials),
                "tokens_per_second": statistics.median(
                    t["tokens_per_second"] for t in trials
                ),
                "peak_allocated_bytes": max(t["peak_allocated_bytes"] for t in trials),
                "peak_reserved_bytes": max(t["peak_reserved_bytes"] for t in trials),
                "prefill_seconds": report["probe"]["prefill_seconds"],
                "time_to_first_token_seconds": report["probe"][
                    "time_to_first_token_seconds"
                ],
                "decode_tokens_per_second": report["probe"][
                    "subsequent_decode_tokens_per_second"
                ],
            }
        )
    if rows:
        with (output / "benchmarks.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    pairs = []
    for length in (32, 256, 768):
        for cache in (False, True):
            for repeat in sorted({r["repeat"] for r in rows}):
                matched = {
                    r["implementation"]: r
                    for r in rows
                    if r["repeat"] == repeat
                    and r["prompt_length"] == length
                    and r["use_cache"] == cache
                }
                if set(matched) != {"baseline", "optimized"}:
                    continue
                base, new = matched["baseline"], matched["optimized"]
                if (
                    base["prompt_sha256"] != new["prompt_sha256"]
                    or base["artifact_fingerprint"] != new["artifact_fingerprint"]
                ):
                    continue
                pairs.append(
                    {
                        "repeat": repeat,
                        "prompt_length": length,
                        "use_cache": cache,
                        "speedup": base["seconds"] / new["seconds"],
                        "generated_ids_equal": base["output_sha256"]
                        == new["output_sha256"],
                        "trials_repeatable": base["repeatable"] and new["repeatable"],
                        "allocated_bytes_saved": base["peak_allocated_bytes"]
                        - new["peak_allocated_bytes"],
                    }
                )
    gate = output / "correctness/report.json"
    result = {
        "correctness_gate_passed": gate.exists()
        and json.loads(gate.read_text(encoding="utf-8")).get("status") == "completed",
        "pairs": pairs,
        "interpretation": "Only claim equivalent optimization after correctness and output ID checks pass.",
    }
    write_json(output / "summary.json", result)
    return result


def archive(output):
    output = Path(output)
    target = output.with_name(output.name + "-reports.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(output))
    return target


def run(value, *, run_gpu=False):
    if not run_gpu:
        return {"status": "dry_plan", "plan": value}
    if value != plan(
        value["repo"],
        value["checkpoint"],
        value["output"],
        repetitions=value["repetitions"],
    ):
        raise ValueError("Settings changed; regenerate the plan")
    output = Path(value["output"])
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    checkpoint = Path(value["checkpoint"])
    if (
        output == checkpoint
        or output in checkpoint.parents
        or checkpoint in output.parents
    ):
        raise ValueError("Output must not overlap checkpoint directory")
    if not (checkpoint / "best.pt").exists():
        raise FileNotFoundError(checkpoint / "best.pt")
    output.mkdir(parents=True)
    manifest = {
        "status": "running",
        "plan": value,
        "jobs": [],
        "source_sha256": {
            str(p.relative_to(Path(value["repo"]))): sha256(p)
            for p in sorted((Path(value["repo"]) / "src/decoderlab").rglob("*.py"))
        },
        "runner_sha256": {
            p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")
        },
    }
    try:
        for job in value["jobs"]:
            directory = output / job["id"]
            directory.mkdir()
            request = {"settings": value, "job": job}
            write_json(directory / "request.json", request)
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("worker.py")),
                "--run-gpu",
                "--request",
                str(directory / "request.json"),
            ]
            row = {"id": job["id"], "status": "running", "command": command}
            manifest["jobs"].append(row)
            write_json(output / "manifest.json", manifest)
            print(
                "Running", job["id"], "cap", job["cap_seconds"], "seconds", flush=True
            )
            stop = threading.Event()
            thread = threading.Thread(
                target=telemetry, args=(directory / "device.csv", stop), daemon=True
            )
            thread.start()
            process = None
            started = time.monotonic()
            try:
                with (directory / "console.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=os.name == "posix",
                    )
                    while True:
                        remaining = job["cap_seconds"] - (time.monotonic() - started)
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, job["cap_seconds"])
                        try:
                            row["exit_code"] = process.wait(timeout=min(30, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            print(
                                job["id"],
                                "running",
                                round(time.monotonic() - started),
                                "seconds",
                                flush=True,
                            )
                report = directory / "report.json"
                row["status"] = (
                    json.loads(report.read_text(encoding="utf-8")).get(
                        "status", "failed"
                    )
                    if report.exists()
                    else "missing_report"
                )
                if row["exit_code"] != 0 and row["status"] == "completed":
                    row["status"] = "failed"
            except subprocess.TimeoutExpired:
                row["status"] = "timeout"
            finally:
                if process is not None:
                    stop_process(process)
                stop.set()
                thread.join(timeout=7)
                row["elapsed_seconds"] = time.monotonic() - started
                write_json(output / "manifest.json", manifest)
                summarize(output)
            print(job["id"], row["status"], flush=True)
        manifest["status"] = (
            "completed"
            if all(j["status"] == "completed" for j in manifest["jobs"])
            else "completed_with_failures"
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
