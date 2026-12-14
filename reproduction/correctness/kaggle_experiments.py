"""GPU notebook orchestration. Import/plan generation never imports torch or runs GPU work."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import json
import os
import signal
import subprocess
import time
import zipfile

TODO = "GPU execution required"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_plan(repo, artifacts, data, hella, harness, output, selected=None):
    """Return exact argument arrays; no subprocesses, files, or imports with GPU effects."""
    repo, output = Path(repo).resolve(), Path(output).resolve()
    selected = set([f"G{i}" for i in range(1, 10)] if selected is None else selected)
    if not selected:
        raise ValueError("Select at least one experiment")
    if selected - {f"G{i}" for i in range(1, 10)}:
        raise ValueError("Unknown experiment ID")
    jobs = []

    def add(
        group,
        name,
        case=None,
        extra=(),
        ddp=False,
        seconds=300,
        script="gpu_checks.py",
        needs=(),
    ):
        if group not in selected:
            return
        command = [sys.executable]
        if ddp:
            command += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
            ]
        command += [
            str(repo / "reproduction/correctness" / script),
            "--run-gpu",
            "--output",
            str(output / name),
        ]
        if script != "gpu_rng_resume.py":
            command += ["--artifacts", str(artifacts)]
        if case:
            command += ["--case", case, "--max-seconds", str(seconds)]
        command += list(map(str, extra))
        jobs.append(
            {
                "group": group,
                "name": name,
                "command": command,
                "timeout_seconds": seconds,
                "ranks": 2 if ddp else 1,
                "needs": list(needs),
                "status": TODO,
            }
        )

    add("G1", "g1", "inference")
    add("G2", "g2", "cache", seconds=600)
    add("G3", "g3", ddp=True, seconds=300, script="gpu_rng_resume.py")
    add(
        "G4",
        "g4-diagnostic",
        "parity",
        ["--hellaswag-path", hella, "--max-examples", 16],
        needs=["hella"],
    )
    add(
        "G4",
        "g4-harness",
        extra=[
            "--hellaswag-path",
            hella,
            "--harness-checkout",
            harness,
            "--max-examples",
            16,
        ],
        script="harness_parity.py",
        seconds=600,
        needs=["hella", "harness"],
    )
    add("G5", "g5", "amp")
    common = [
        "--data",
        data,
        "--microbatch",
        8,
        "--accumulation",
        4,
        "--warmup",
        20,
        "--steps",
        50,
    ]
    for mode in ("eager", "reduce-overhead"):
        for trial in (1, 2):
            add(
                "G6",
                f"g6-{mode}-{trial}",
                "throughput",
                common + ["--compile-mode", mode, "--prefetch", 0],
                ddp=True,
                needs=["data"],
            )
    add(
        "G7",
        "g7",
        "overhead",
        [
            "--data",
            data,
            "--hellaswag-path",
            hella,
            "--max-examples",
            10042,
            "--eval-batches",
            20,
            "--microbatch",
            8,
            "--accumulation",
            4,
            "--compile-mode",
            "reduce-overhead",
        ],
        ddp=True,
        seconds=900,
        needs=["data", "hella"],
    )
    for queue in (0, 8):
        for trial in (1, 2):
            add(
                "G8",
                f"g8-q{queue}-{trial}",
                "throughput",
                common + ["--compile-mode", "reduce-overhead", "--prefetch", queue],
                ddp=True,
                needs=["data"],
            )
    for trial in (1, 2):
        extra = [
            "--data",
            data,
            "--microbatch",
            4,
            "--accumulation",
            8,
            "--warmup",
            20,
            "--steps",
            50,
            "--compile-mode",
            "reduce-overhead",
            "--prefetch",
            0,
        ]
        add("G9", f"g9-b4-a8-{trial}", "throughput", extra, ddp=True, needs=["data"])
    return jobs


def _separate(output, protected):
    output = Path(output).resolve()
    for path in protected:
        path = Path(path).resolve()
        if output == path or output in path.parents or path in output.parents:
            raise ValueError(f"Output overlaps input: {path}")


def inspect_reports(directory, ranks):
    """A zero exit code alone is not a successful correctness measurement."""
    directory = Path(directory)
    reports = []
    if (directory / "parity.json").is_file():
        reports.append(json.loads((directory / "parity.json").read_text()))
        if reports[0].get("short_comparable_passed") is not True:
            return {
                "verified": False,
                "reason": "Harness comparison did not explicitly pass",
            }
    else:
        for rank in range(ranks):
            path = directory / f"rank-{rank}.json"
            if not path.is_file():
                return {"verified": False, "reason": f"Missing {path.name}"}
            reports.append(json.loads(path.read_text()))
        if any(report.get("passed") is not True for report in reports):
            return {"verified": False, "reason": "A rank did not explicitly pass"}
    if any(
        report.get("passed") is False
        or report.get("short_comparable_passed") is False
        or report.get("status") == "failed"
        for report in reports
    ):
        return {"verified": False, "reason": "Runner reported failure"}
    measurements = []
    for report in reports:
        measurements += [
            m["seconds"]
            for m in report.get("measurements", [])
            if m.get("name") == "measured_training_window"
        ]
    result = {
        "verified": True,
        "reason": "Reports collected; review required for criteria and parity categories",
    }
    if measurements and len(measurements) == ranks:
        tokens = {r.get("tokens") for r in reports}
        if len(tokens) == 1 and None not in tokens:
            result["global_tokens_per_second"] = tokens.pop() / max(measurements)
    return result


def run_plan(
    plan,
    repo,
    artifacts,
    data,
    hella,
    harness,
    output,
    *,
    run_gpu=False,
    total_seconds=7200,
    stop_on_failure=False,
):
    """Linux/Kaggle only. Hard per-job and aggregate supervision includes compilation/startup."""
    if not run_gpu:
        raise PermissionError(TODO + ": set RUN_GPU=True in the experiment notebook")
    if os.name != "posix":
        raise RuntimeError("This process-group supervisor targets Linux/Kaggle")
    if total_seconds <= 0:
        raise ValueError("Positive total_seconds required")
    repo, artifacts, output = (Path(p).resolve() for p in (repo, artifacts, output))
    _separate(output, [repo, artifacts, data, hella, harness])
    if output.exists():
        raise FileExistsError("Use a fresh output directory for every notebook run")
    for name in ("best.pt", "config.yaml", "tokenizer.json"):
        if not (artifacts / name).is_file():
            raise FileNotFoundError(artifacts / name)
    needed = {key for job in plan for key in job["needs"]}
    if "data" in needed and not all(
        (Path(data) / split).is_dir() for split in ("train", "validation")
    ):
        raise FileNotFoundError(
            "DATA must contain train/ and validation/ prepared shards"
        )
    if "hella" in needed and not Path(hella).is_file():
        raise FileNotFoundError(hella)
    if "harness" in needed:
        commit = subprocess.check_output(
            ["git", "-C", str(harness), "rev-parse", "HEAD"], text=True
        ).strip()
        if subprocess.check_output(
            ["git", "-C", str(harness), "status", "--porcelain"], text=True
        ).strip():
            raise ValueError(
                "HARNESS must be a clean pinned Git checkout, including .git"
            )
    else:
        commit = None
    # Never replace Kaggle's torch package or install dependencies automatically.
    import numpy  # noqa: F401 - Validate that the installed dependency can actually import.
    import tokenizers  # noqa: F401 - Validate that the installed dependency can actually import.
    import torch
    import yaml  # noqa: F401 - Validate that the installed dependency can actually import.

    if not torch.cuda.is_available() or torch.cuda.device_count() < max(
        j["ranks"] for j in plan
    ):
        raise RuntimeError(
            "Select two CUDA GPUs for the complete plan; no CPU/single-GPU substitution"
        )
    if "harness" in needed:
        import lm_eval

        if not Path(lm_eval.__file__).resolve().is_relative_to(Path(harness).resolve()):
            raise ValueError(
                "lm_eval must be installed from HARNESS; see notebook setup instructions"
            )
    output.mkdir(parents=True)
    started = time.monotonic()
    inputs = {p.name: sha256(p) for p in artifacts.iterdir() if p.is_file()}
    source = {
        str(p.relative_to(repo)): sha256(p)
        for base in ("src", "scripts", "reproduction")
        for p in (repo / base).rglob("*.py")
    }
    env = os.environ.copy()
    env.pop("DECODERLAB_DDP_CPU", None)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    env["PYTHONPATH"] = str(repo / "src") + os.pathsep + env.get("PYTHONPATH", "")
    (output / "logs").mkdir()
    manifest = {
        "classification": "Measured GPU result",
        "review_status": "Result interpretation pending",
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpus": [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
        "input_sha256": inputs,
        "source_sha256": source,
        "harness_commit": commit,
        "hellaswag_sha256": sha256(hella) if "hella" in needed else None,
        "total_budget_seconds": total_seconds,
        "plan": plan,
        "results": [],
    }

    def save():
        (output / "experiment_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    save()
    aborted = False
    try:
        for job in plan:
            remaining = total_seconds - (time.monotonic() - started)
            if aborted or remaining <= 0:
                manifest["results"].append(
                    {
                        "name": job["name"],
                        "status": TODO,
                        "reason": "Stopped or total budget exhausted",
                    }
                )
                save()
                continue
            duration = min(job["timeout_seconds"], remaining)
            print(f"Running {job['name']} (hard timeout {duration:.0f}s)", flush=True)
            before = time.monotonic()
            result = {
                "name": job["name"],
                "command": job["command"],
                "status": "started",
            }
            process = None
            with (output / "logs" / (job["name"] + ".log")).open(
                "w", encoding="utf-8"
            ) as log:
                try:
                    process = subprocess.Popen(
                        job["command"],
                        cwd=repo,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    result["returncode"] = process.wait(timeout=duration)
                    result["status"] = (
                        "completed" if result["returncode"] == 0 else "failed"
                    )
                except subprocess.TimeoutExpired:
                    result["status"] = "timeout"
                except OSError as exc:
                    result.update(status="failed", error=repr(exc))
                finally:
                    if process is not None:
                        # Also terminate lingering torchrun workers if the launcher exited.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
            result["wall_seconds"] = time.monotonic() - before
            if result["status"] == "completed":
                try:
                    result["reports"] = inspect_reports(
                        output / job["name"], job["ranks"]
                    )
                    if not result["reports"]["verified"]:
                        result["status"] = "failed"
                except (ValueError, OSError) as exc:
                    result.update(status="failed", report_error=str(exc))
            manifest["results"].append(result)
            save()
            print(result["name"], result["status"], flush=True)
            if stop_on_failure and result["status"] != "completed":
                aborted = True
    finally:
        manifest["input_sha256_after"] = {
            p.name: sha256(p) for p in artifacts.iterdir() if p.is_file()
        }
        manifest["original_bundle_unchanged"] = inputs == manifest["input_sha256_after"]
        manifest["wall_seconds"] = time.monotonic() - started
        save()
    return manifest


def archive_reports(output):
    """Collect report files only: never weights, corpus shards, tokenizer copies or caches."""
    output = Path(output).resolve()
    target = output.parent / (output.name + "-reports.zip")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(output)
            if any(
                part
                in {"checkpoint", ".artifacts", "dataset_cache", "data", "__pycache__"}
                for part in relative.parts
            ):
                continue
            if (
                path.suffix not in {".json", ".jsonl", ".log", ".txt", ".csv"}
                or path.name == "tokenizer.json"
            ):
                continue
            archive.write(path, relative)
    return target
