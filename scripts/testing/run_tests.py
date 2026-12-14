"""Run selected tests in isolated CPU/GPU phases and save an offline report."""

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.console_output import Console, captured, cli, duration, stream_command  # noqa: E402
from scripts.testing import test_results as reports  # noqa: E402
from scripts.testing import windows_compatibility  # noqa: E402


def publish_entry(work, base, *, coverage_only=False):
    coverage_home = ROOT / "test-results/coverage/index.html"
    record = json.loads((work / "run.json").read_text(encoding="utf-8"))
    homes = [] if coverage_only else [base / "index.html"]
    if (
        coverage_only
        or record.get("coverage", {}).get("available")
        or not coverage_home.exists()
    ):
        homes.append(coverage_home)
    for home in homes:
        home.parent.mkdir(parents=True, exist_ok=True)
        target = os.path.relpath(work / "index.html", home.parent).replace(os.sep, "/")
        home.write_text(
            f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={target}"><a href="{target}">Latest test dashboard</a>',
            encoding="utf-8",
        )


def selection(tier=None, test_type=None):
    from tests.execution import TEST_TYPES, validate_tiers

    if test_type:
        return sorted(
            "tests/" + p.relative_to(ROOT / "tests").as_posix()
            for p in (ROOT / "tests" / TEST_TYPES[test_type]).rglob("test_*.py")
        )
    return ["tests/" + name + ".py" for name in validate_tiers(ROOT)[tier or "full"]]


def worker(compute, arguments, output):
    """Only this fresh subprocess imports PyTorch; CPU routing stays guarded."""
    from scripts.testing.coverage_views import environment

    sys.path.insert(0, str(ROOT / "src"))
    import decoderlab

    if not Path(decoderlab.__file__).resolve().is_relative_to(ROOT / "src"):
        raise ValueError(
            "Tests must import the selected checkout, not another installation"
        )
    reports.write(
        output / "environment.json",
        {
            **environment(),
            "compute": compute,
            "package_origin": str(decoderlab.__file__),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_ddp": os.environ.get("DECODERLAB_DDP_CPU"),
            "nvidia_dll_pin_requested": os.environ.get(windows_compatibility.PIN),
        },
    )
    from scripts.testing.test_journal import TestJournal

    journal = TestJournal(output)
    if compute == "cpu":
        from scripts.testing import run_cpu_regression

        sys.argv = [str(run_cpu_regression.__file__), "--explicit-cpu-mode", *arguments]
        try:
            return int(run_cpu_regression.main(plugins=[journal]))
        finally:
            journal.close()
    import pytest

    try:
        return int(
            pytest.main([*arguments, "-m", "gpu", "--run-gpu"], plugins=[journal])
        )
    finally:
        journal.close()


def execute(command, env, log, *, activity=None, verbose=False):
    return stream_command(
        command, env, log, cwd=ROOT, activity=activity, verbose=verbose
    )


def run_phase(
    work, compute, paths, coverage, *, python=None, console=None, verbose=False
):
    output = work / compute
    output.mkdir()
    if not paths:
        (output / "pytest.log").write_text(
            "No test modules selected; pytest was not executed.\n", encoding="utf-8"
        )
        (output / "junit.xml").write_text("<testsuites/>", encoding="utf-8")
        reports.write(
            output / "environment.json",
            {"requested_compute": compute, "executed": False},
        )
        record = {
            "compute": compute,
            "exit_code": None,
            "effective_exit": 5,
            "status": "empty selection",
            "counts": {},
            "cases": [],
            "command": [],
        }
        reports.write(output / "run.json", record)
        return record
    env = os.environ.copy()
    env.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONIOENCODING="utf-8",
    )
    if compute == "cpu":
        env.update(
            CUDA_VISIBLE_DEVICES="-1",
            DECODERLAB_DDP_CPU="1",
            DECODERLAB_TEST_CPU_ONLY="1",
        )
    else:
        env.pop("DECODERLAB_DDP_CPU", None)
        env["DECODERLAB_TEST_CPU_ONLY"] = "0"
    windows_compatibility.apply_environment(ROOT, env, compute)
    if compute == "cpu" and env.get(windows_compatibility.PIN):
        env.setdefault("DECODERLAB_TEST_PIN_LOG_DIR", str(output / "compatibility"))
    arguments = [
        *paths,
        "-q",
        "-p",
        "no:cacheprovider",
        f"--junitxml={output / 'junit.xml'}",
        # A short, unique OS-temp path avoids Windows MAX_PATH inside checkpoint
        # and extracted-source fixtures. Never reuse another run's scratch tree.
        f"--basetemp={tempfile.mkdtemp(prefix='decoderlab-' + compute + '-')}",
    ]
    if compute == "cpu":
        arguments += ["-W", "error"]
    if coverage:
        data = output / "coverage/data"
        data.mkdir(parents=True)
        env["COVERAGE_FILE"] = str(data / ".coverage")
        # Explicit plugin: unrelated globally installed pytest plugins stay disabled.
        arguments += [
            "-p",
            "pytest_cov",
            f"--cov={ROOT / 'src/decoderlab'}",
            "--cov-branch",
            f"--cov-config={ROOT / 'pyproject.toml'}",
            "--cov-report=term-missing",
        ]
    command = [
        str(python or sys.executable),
        str(Path(__file__).resolve()),
        "--worker",
        compute,
        "--worker-output",
        str(output),
        "--",
        *arguments,
    ]
    if console is None:
        print(f"\n{compute.upper()} phase:", command, flush=True)
    started = time.monotonic()
    if console is None:
        code = execute(command, env, output / "pytest.log")
    else:
        with console.activity(compute.upper(), tests=output) as activity:
            code = execute(
                command, env, output / "pytest.log", activity=activity, verbose=verbose
            )
    diagnostic = windows_compatibility.native_fault(
        code,
        (output / "pytest.log").read_text(encoding="utf-8", errors="replace"),
        compute,
    )
    invalid_junit = False
    try:
        rows = reports.cases(output / "junit.xml")
    except ET.ParseError:
        rows = []
        invalid_junit = True
    evidence = "JUnit"
    if invalid_junit or not (output / "junit.xml").exists():
        from scripts.testing.test_journal import read

        rows = read(output)
        evidence = "partial journal; process did not produce JUnit"
    counts = dict(Counter(r["status"] for r in rows))
    selection_file = output / "selection.json"
    selection_info = (
        json.loads(selection_file.read_text(encoding="utf-8"))
        if selection_file.exists()
        else {}
    )
    no_gpu_tests = (
        compute == "gpu"
        and code == 5
        and not rows
        and not invalid_junit
        and (output / "junit.xml").exists()
        and selection_info.get("selected") == 0
        and selection_info.get("deselected", 0) > 0
        and selection_info.get("collection_errors") == 0
    )
    status = (
        "not applicable"
        if no_gpu_tests
        else "interrupted"
        if code == 130
        else "incomplete"
        if code == 0 and evidence.startswith("partial")
        else "empty selection"
        if code == 5 or (code == 0 and not rows)
        else "failed"
        if code or invalid_junit or counts.get("failed") or counts.get("error")
        else "all skipped"
        if not counts.get("passed")
        else "passed"
    )
    effective = (
        0
        if no_gpu_tests
        else code
        if code
        else 0
        if status == "passed"
        else 5
        if status in {"empty selection", "all skipped", "incomplete"}
        else 1
    )
    record = {
        "compute": compute,
        "case_evidence": evidence,
        "wall_seconds": time.monotonic() - started,
        "exit_code": code,
        "effective_exit": effective,
        "status": status,
        "command": command,
        "counts": counts,
        "cases": rows,
    }
    if diagnostic:
        record.update(
            status="native fault detected",
            effective_exit=code or 1,
            diagnostic=diagnostic,
        )
        reports.write(output / "diagnostic.json", diagnostic)
        if console is None:
            print(diagnostic["message"], flush=True)
    if no_gpu_tests:
        record["reason"] = "Selected modules contain no GPU-marked tests"
        record["selection"] = selection_info
    collected = output / "collection.json"
    if collected.exists():
        record["collected_cases"] = len(
            json.loads(collected.read_text(encoding="utf-8"))
        )
        record["unreported_cases"] = max(0, record["collected_cases"] - len(rows))
    reports.write(output / "run.json", record)
    if console is not None:
        level = (
            "PASS"
            if record["effective_exit"] == 0
            else "WARN"
            if record["effective_exit"] == 130
            else "FAIL"
        )
        if record["status"] == "not applicable":
            level = "SKIP"
        totals = ", ".join(
            f"{count} {name}" for name, count in counts.items()
        ) or record.get("reason", "No results")
        console.line(
            level,
            f"{compute.upper()} | {record['status']} | {totals} | {duration(record['wall_seconds'])}",
        )
        if record["effective_exit"]:
            failures = [row for row in rows if row["status"] in {"failed", "error"}]
            for row in failures[:3]:
                detail = row.get("detail", "").splitlines()
                console.line(
                    "FAIL",
                    row["id"].split("::")[-1]
                    + (": " + detail[0][:160] if detail else ""),
                )
            if len(failures) > 3:
                console.line(
                    "INFO", f"{len(failures) - 3} more failures in the full log"
                )
            if not failures and not diagnostic:
                reason = next(
                    (
                        line
                        for line in (output / "pytest.log")
                        .read_text(encoding="utf-8", errors="replace")
                        .splitlines()
                        if line.startswith(
                            ("ERROR", "ImportError", "ModuleNotFoundError")
                        )
                    ),
                    "",
                )
                if reason:
                    console.line("FAIL", reason[:180])
            if diagnostic:
                console.line(
                    "WARN",
                    "Access violation; assertion results do not establish clean native execution.",
                )
                if compute == "cpu":
                    console.line(
                        "INFO",
                        "For the NVIDIA driver issue: Tests > Windows compatibility > Enable, then run again.",
                    )
            console.artifact("Log", output / "pytest.log", ROOT)
        elif activity.warnings:
            console.artifact("Warnings log", output / "pytest.log", ROOT)
    return record


def main(argv=None):
    from tests.execution import TEST_TYPES, TIERS

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tier", choices=tuple(TIERS))
    group.add_argument("--type", choices=tuple(TEST_TYPES))
    parser.add_argument("--compute", choices=("cpu", "gpu", "cpu+gpu"), default="cpu")
    parser.add_argument(
        "--cpu-python",
        type=Path,
        help="Optional separate CPU environment, e.g. a Windows CPU-wheel environment",
    )
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--render-latest", action="store_true")
    parser.add_argument(
        "--render-latest-coverage",
        action="store_true",
        help="Rebuild the most recent saved coverage-bearing report without running tests",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Compact terminal output; raw output remains in logs",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Also stream full subprocess output in human mode",
    )
    parser.add_argument("--worker", choices=("cpu", "gpu"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args, remainder = parser.parse_known_args(argv)
    if args.worker:
        if args.worker_output is None:
            parser.error("Worker output required")
        return worker(
            args.worker,
            remainder[1:] if remainder[:1] == ["--"] else remainder,
            args.worker_output,
        )
    if remainder:
        parser.error("Unknown options: " + " ".join(remainder))
    base = ROOT / "test-results/tests"
    if args.render_latest or args.render_latest_coverage:
        if args.render_latest and args.render_latest_coverage:
            parser.error("Choose the latest test report or latest coverage report")
        if args.render_latest_coverage:
            coverage_pointer = base / "latest-coverage.json"
            if coverage_pointer.exists():
                pointer = json.loads(coverage_pointer.read_text(encoding="utf-8"))
            else:
                candidates = [
                    p
                    for p in (base / "runs").glob("*/run.json")
                    if json.loads(p.read_text(encoding="utf-8"))
                    .get("coverage", {})
                    .get("available")
                ]
                if not candidates:
                    raise ValueError(
                        "No saved coverage measurements. Use Coverage > Generate first."
                    )
                pointer = {
                    "id": max(candidates, key=lambda p: p.stat().st_mtime).parent.name
                }
        else:
            pointer = json.loads((base / "latest.json").read_text(encoding="utf-8"))
        work = base / "runs" / pointer["id"]
        if work.parent != base / "runs" or not work.resolve().is_relative_to(
            base.resolve()
        ):
            raise ValueError("Unsafe report path")
        record = json.loads((work / "run.json").read_text(encoding="utf-8"))
        if args.render_latest_coverage and not record.get("coverage", {}).get(
            "available"
        ):
            raise ValueError("Selected saved report has no coverage measurements")
        if args.human:
            console = Console()
            with captured(console, "Refresh report", work / "reporting.log"):
                reports.render(work, record)
            console.line(
                "PASS",
                f"Saved report rebuilt | run {pointer['id']} | coverage {'available' if record.get('coverage', {}).get('available') else 'not collected'}",
            )
        else:
            reports.render(work, record)
        publish_entry(work, base, coverage_only=args.render_latest_coverage)
        if args.render_latest_coverage:
            reports.write(base / "latest-coverage.json", pointer)
        report_home = (
            ROOT / "test-results/coverage/index.html"
            if args.render_latest_coverage
            else base / "index.html"
        )
        if args.human:
            console.artifact("Report", report_home, ROOT)
        else:
            print("Report:", report_home)
        return 0
    paths = selection(args.tier, args.type)
    cpu_python = args.cpu_python
    settings_path = ROOT / ".vscode/task-python.json"
    if cpu_python is None and settings_path.exists():
        value = json.loads(settings_path.read_text(encoding="utf-8")).get("cpu_python")
        cpu_python = Path(value) if value else None
    if args.compute == "gpu":
        cpu_python = None
    if cpu_python is not None:
        cpu_python = cpu_python.expanduser().resolve()
    if cpu_python is not None and not cpu_python.is_file():
        parser.error("CPU interpreter does not exist: " + str(cpu_python))
    phases = ["cpu", "gpu"] if args.compute == "cpu+gpu" else [args.compute]
    plan = {
        "selection": {"type": args.type}
        if args.type
        else {"tier": args.tier or "full"},
        "compute": args.compute,
        "phases": phases,
        "modules": paths,
        "coverage": args.coverage,
        "cpu_only": args.compute == "cpu",
        "cpu_python": str(cpu_python or sys.executable),
    }
    if args.plan or not args.human:
        print(json.dumps(plan, indent=2), flush=True)
    if args.plan:
        return 0
    console = Console() if args.human else None
    started = time.monotonic()
    if console:
        console.line(
            "INFO",
            f"Tests | {args.type or args.tier or 'full'} | {args.compute} | {len(paths)} modules",
        )
        console.line(
            "INFO",
            f"Launcher: {Path(sys.prefix).name} | Python {sys.version.split()[0]}",
        )
    run_id = uuid.uuid4().hex[:12]
    work = base / "runs" / run_id
    work.mkdir(parents=True)
    before = reports.fingerprint(ROOT)
    record = {
        **plan,
        "fingerprints": before,
        "coverage_requested": args.coverage,
        "coverage": {},
        "phases": [],
        "status": "running",
        "coverage_scope": "Complete project selection"
        if not args.type and args.tier in {None, "full"} and args.compute != "gpu"
        else "Partial selection (diagnostic)",
    }
    code = 1
    try:
        for compute in phases:
            result = run_phase(
                work,
                compute,
                paths,
                args.coverage,
                python=cpu_python if compute == "cpu" else None,
                **({"console": console, "verbose": args.verbose} if console else {}),
            )
            record["phases"].append(result)
            if console:
                with captured(
                    console, "Update report", work / "reporting.log", announce=False
                ):
                    reports.render(work, record)
            else:
                reports.render(work, record)
            if result["effective_exit"] == 130:
                break
        if reports.fingerprint(ROOT) != before:
            raise ValueError(
                "Source/tests/configuration changed during execution; coverage cannot be combined"
            )
        if args.coverage:
            if len(record["phases"]) != len(phases) or any(
                p["effective_exit"] for p in record["phases"]
            ):
                record["coverage_scope"] = "Incomplete/failed execution (diagnostic)"
            if console:
                with captured(console, "Coverage reports", work / "reporting.log"):
                    record["coverage"] = reports.combine_coverage(
                        ROOT, work, record["phases"]
                    )
            else:
                record["coverage"] = reports.combine_coverage(
                    ROOT, work, record["phases"]
                )
        code = next(
            (p["effective_exit"] for p in record["phases"] if p["effective_exit"]), 0
        )
        if args.coverage and not record["coverage"]["available"]:
            code = code or 1
        record["status"] = (
            "native fault detected"
            if any(p["status"] == "native fault detected" for p in record["phases"])
            else "not applicable"
            if code == 0
            and all(p["status"] == "not applicable" for p in record["phases"])
            else "passed"
            if code == 0
            else "interrupted"
            if code == 130
            else "incomplete"
            if any(
                p["status"] in {"empty selection", "all skipped", "incomplete"}
                for p in record["phases"]
            )
            else "failed"
        )
        return code
    except Exception as error:
        record["error"] = str(error)
        raise
    finally:
        if record["status"] == "running":
            record["status"] = "failed"
        record["exit_code"] = code
        try:
            if console:
                with captured(console, "Finalize report", work / "reporting.log"):
                    reports.render(work, record)
            else:
                reports.render(work, record)
        except Exception as error:
            record.update(status="failed", exit_code=1, report_error=str(error))
            reports.write(work / "run.json", record)
            raise
        reports.write(base / "latest.json", {"id": run_id})
        if record.get("coverage", {}).get("available"):
            reports.write(base / "latest-coverage.json", {"id": run_id})
        publish_entry(work, base)
        if console:
            if record.get("coverage", {}).get("available"):
                metrics = record["coverage"]
                scope = (
                    "partial"
                    if record["coverage_scope"].startswith("Partial")
                    else "diagnostic"
                    if record["coverage_scope"].startswith("Incomplete")
                    else "complete"
                )
                console.line(
                    "INFO",
                    f"Coverage ({scope}) | statements {metrics['statement_percent']:.1f}% | branches {metrics['branch_percent']:.1f}% | combined {metrics['combined_percent']:.1f}%",
                )
            console.line(
                "PASS" if code == 0 else "WARN" if code == 130 else "FAIL",
                f"Tests | {record['status']} | {duration(time.monotonic() - started)}",
            )
            if record.get("error"):
                console.line("FAIL", record["error"])
            console.artifact("Report", ROOT / "test-results/coverage/index.html", ROOT)
        else:
            print("Report:", ROOT / "test-results/coverage/index.html", flush=True)


if __name__ == "__main__":
    raise SystemExit(cli(main, ROOT, "Tests"))
