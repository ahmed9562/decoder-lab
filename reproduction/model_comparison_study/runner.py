"""Bounded independent-harness orchestration and paired quality summaries."""

import csv
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from protocol import MODELS, plan
from setup_resources import sha, write
from support import stop_process, telemetry


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def describe(value):
    print(json.dumps(value, indent=2), flush=True)
    print(
        f"{len(value['jobs'])} execution jobs: CPU adapter plus selected-model jobs. Parts have independent budgets and archives; no timing leaderboard.",
        flush=True,
    )
    print(
        "Setup downloads external resources and installs dependencies; evaluation is offline. DecoderLab checkpoint must be supplied locally.",
        flush=True,
    )
    print(
        "Full runs require their own gate plus CPU adapter. A failed model does not block unrelated models. Missing resources stay explicit.",
        flush=True,
    )
    print(
        "Aggregate cap:",
        value["settings"]["total_seconds"],
        "seconds; hard-cap sum (not runtime estimate):",
        sum(j["cap_seconds"] for j in value["jobs"]),
        flush=True,
    )


def paired_bootstrap(a, b, repetitions=10000, seed=42):
    import numpy as np

    if not a or len(a) != len(b):
        raise ValueError("Paired observations must have matching nonzero lengths")
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, repetitions, 100):
        indices = rng.integers(
            0, len(delta), size=(min(100, repetitions - start), len(delta))
        )
        draws.extend(delta[indices].mean(axis=1).tolist())
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "difference_percentage_points": 100 * float(delta.mean()),
        "ci95_percentage_points": [100 * float(lo), 100 * float(hi)],
        "bootstrap_repetitions": repetitions,
        "seed": seed,
        "interpretation": "Paired question-resampling interval; conditional on this dataset/checkpoint; not training-seed uncertainty. Exploratory, unadjusted multiple comparisons.",
    }


def summarize(output):
    output = Path(output)
    if not (output / "manifest.json").exists():
        return {}
    manifest = read(output / "manifest.json")
    if manifest["plan"]["settings"]["part"] == "diagnostics":
        rows = [
            read(output / j["id"] / "report.json")
            for j in manifest["jobs"]
            if (output / j["id"] / "report.json").exists()
        ]
        result = {
            "part": "diagnostics",
            "reports": rows,
            "scope": "Subset diagnostics only; publication results remain in Part 1",
        }
        write(output / "summary.json", result)
        return result
    rows = []
    predictions = {}
    for name, hub in MODELS:
        path = output / (name + "-full") / "report.json"
        report = read(path) if path.exists() else {}
        status = next(
            (j["status"] for j in manifest["jobs"] if j["id"] == name + "-full"),
            "not_run",
        )
        row = {"model": name, "hub": hub or "local DecoderLab", "status": status}
        if status == "completed" and report.get("status") == "completed":
            metrics = report["metrics"]
            row.update(
                parameters=report["parameters"],
                examples=report["examples"],
                accuracy=metrics["acc,none"],
                accuracy_norm=metrics["acc_norm,none"],
                accuracy_stderr=metrics.get("acc_stderr,none"),
                accuracy_norm_stderr=metrics.get("acc_norm_stderr,none"),
                overflow_candidates=report["overflow_candidates"],
                batch_size=1,
            )
            predictions[name] = read(output / (name + "-full") / "predictions.json")
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    paired = {}
    if "decoderlab" in predictions:
        a = sorted(predictions["decoderlab"], key=lambda r: r["id"])
        for name, b in predictions.items():
            if name == "decoderlab":
                continue
            b = sorted(b, key=lambda r: r["id"])
            if [(r["id"], r["label"]) for r in a] != [(r["id"], r["label"]) for r in b]:
                raise ValueError("Question/label identity differs across models")
            paired[name] = {
                metric: paired_bootstrap(
                    [r[metric] for r in a],
                    [r[metric] for r in b],
                    manifest["plan"]["settings"]["bootstrap_repetitions"],
                )
                for metric in ("correct", "normalized_correct")
            }
    result = {
        "models": rows,
        "decoderlab_minus_external": paired,
        "scope": "Shared pinned HFLM task, native tokenizers, FP32, max1024; per-model batch recorded in plan, not matched training or throughput comparison",
    }
    write(output / "summary.json", result)
    return result


def archive(output):
    output = Path(output)
    target = output.with_name(output.name + "-reports.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(output).as_posix())
    return str(target)


def run(value, run_gpu=False):
    if not run_gpu:
        return {"status": "dry_plan", "plan": value}
    s = value["settings"]
    if value != plan(
        s["repo"],
        s["checkpoint"],
        s["resources"],
        s["output"],
        total_seconds=s["total_seconds"],
        models=s["models"],
        batch_size=s["batch_size"],
        part=s["part"],
        quality_output=s["quality_output"],
        diagnostic_examples=s["diagnostic_examples"],
    ):
        raise ValueError("Settings changed; regenerate plan")
    output = Path(s["output"])
    if output.exists():
        raise FileExistsError("Choose a fresh output")
    for path in [
        Path(s["checkpoint"]) / "best.pt",
        Path(s["repo"]) / "src/decoderlab/model.py",
        Path(s["resources"]) / "resources.json",
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if (
        s["part"] == "diagnostics"
        and not (Path(s["quality_output"]) / "manifest.json").is_file()
    ):
        raise ValueError("Run Part 1 first or select its saved output path")
    lock = read(Path(s["resources"]) / "resources.json")
    if lock["dataset"].get("status") != "ready":
        raise ValueError("Dataset download is incomplete")
    output.mkdir(parents=True)
    manifest = {
        "status": "running",
        "plan": value,
        "resources": lock,
        "jobs": [],
        "source_sha256": {
            p.relative_to(s["repo"]).as_posix(): sha(p)
            for p in (Path(s["repo"]) / "src/decoderlab").rglob("*.py")
        },
        "experiment_sha256": {
            p.name: sha(p) for p in Path(__file__).parent.glob("*.py")
        },
    }
    started = time.monotonic()
    try:
        for job in value["jobs"]:
            remaining = s["total_seconds"] - (time.monotonic() - started)
            skip = None
            completed = {
                j["id"] for j in manifest["jobs"] if j["status"] == "completed"
            }
            if (
                job["model"] != "decoderlab"
                and lock["models"].get(job["model"], {}).get("status") != "ready"
            ):
                skip = "resource_unavailable"
            if job["case"] != "cpu" and "cpu-adapter" not in completed:
                skip = "cpu_adapter_gate_failed"
            if job["case"] == "full" and job["model"] + "-gate" not in completed:
                skip = "model_gate_failed"
            if job["case"] == "diagnostics":
                base = Path(s["quality_output"])
                prior = base / (job["model"] + "-full") / "report.json"
                if not prior.exists() or read(prior).get("status") != "completed":
                    skip = "part1_model_unavailable"
            if remaining <= 1:
                skip = "budget_exhausted"
            record = {"id": job["id"], "status": skip or "running"}
            manifest["jobs"].append(record)
            write(output / "manifest.json", manifest)
            if skip:
                print(job["id"], skip, flush=True)
                continue
            directory = output / job["id"]
            directory.mkdir()
            write(directory / "request.json", {"settings": s, "job": job})
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("worker.py")),
                "--request",
                str(directory / "request.json"),
            ]
            if job["case"] != "cpu":
                cmd.append("--run-gpu")
            cap = min(remaining, job["cap_seconds"])
            record["command"] = cmd
            print("Running", job["id"], "cap", round(cap), "seconds", flush=True)
            process = None
            stop = threading.Event()
            thread = None
            try:
                if job["case"] != "cpu":
                    thread = threading.Thread(
                        target=telemetry,
                        args=(directory / "device.csv", stop),
                        daemon=True,
                    )
                    thread.start()
                env = {
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "HF_HUB_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1",
                }
                env["CUDA_VISIBLE_DEVICES"] = "-1" if job["case"] == "cpu" else "0"
                launched = time.monotonic()
                with (directory / "console.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=os.name == "posix",
                    )
                    while process.poll() is None:
                        left = cap - (time.monotonic() - launched)
                        if left <= 0:
                            raise subprocess.TimeoutExpired(cmd, cap)
                        try:
                            process.wait(timeout=min(30, left))
                        except subprocess.TimeoutExpired:
                            print(
                                job["id"],
                                "still running",
                                round(time.monotonic() - launched),
                                "s",
                                flush=True,
                            )
                report = (
                    read(directory / "report.json")
                    if (directory / "report.json").exists()
                    else {}
                )
                record.update(
                    exit_code=process.returncode,
                    status="completed"
                    if process.returncode == 0 and report.get("status") == "completed"
                    else report.get("status", "failed"),
                )
                if report.get("error"):
                    print(report["error"], flush=True)
            except subprocess.TimeoutExpired:
                record["status"] = "timeout"
            except Exception as exc:  # noqa: BLE001 - Record one job failure without losing independent models.
                record.update(status="failed", error=str(exc))
            finally:
                if process is not None:
                    stop_process(process)
                stop.set()
                if thread is not None:
                    thread.join(timeout=7)
                write(output / "manifest.json", manifest)
            print(job["id"], record["status"], flush=True)
        manifest["status"] = (
            "completed"
            if all(j["status"] == "completed" for j in manifest["jobs"])
            else "incomplete"
        )
    finally:
        write(output / "manifest.json", manifest)
        try:
            summarize(output)
        finally:
            print("Download:", archive(output), flush=True)
    return manifest
