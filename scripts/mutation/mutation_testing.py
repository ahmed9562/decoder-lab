"""Frozen mutation workspace: setup, run/resume, inspect and report."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import uuid
from contextlib import contextmanager
from importlib import metadata

ROOT = Path(__file__).resolve().parents[2]
VERSION = "3.10.0"


def execution_supported():
    release = platform.release().lower()
    return sys.platform == "linux" and ("microsoft" not in release or "wsl2" in release)


GUARD = """

def pytest_configure(config):
    import os
    import decoderlab
    root = Path(os.environ["DECODERLAB_MUTATION_WORKSPACE"]).resolve()
    origin = Path(decoderlab.__file__).resolve()
    paths = ("src",) if os.environ.get("DECODERLAB_MUTATION_PREFLIGHT") == "1" else ("src", "mutants/src")
    assert any(origin.is_relative_to(root / p) for p in paths), origin
    def forbid_cuda(*args, **kwargs):
        raise AssertionError("Mutation testing attempted CUDA initialization")
    torch.cuda._lazy_init = forbid_cuda
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    if metadata.version("mutmut") != VERSION:
        raise ValueError(f"Install the mutation extra: mutmut=={VERSION} is required")
    packages = [
        list(pair)
        for pair in sorted(
            {(d.metadata["Name"].lower(), d.version) for d in metadata.distributions()}
        )
    ]
    return {
        "python": platform.python_version(),
        "platform": sys.platform,
        "packages": packages,
    }


def work_path(root, work):
    from scripts.mutation.campaigns import validate_path

    return validate_path(root, work)


def validate_config(root, config):
    files = ["src/decoderlab/" + p for names in config["scope"].values() for p in names]
    tests = config["tests"]
    support = config.get("support_files", [])
    if not isinstance(support, list) or not all(isinstance(n, str) for n in support):
        raise ValueError(
            "support_files must be a list of project-relative Python files"
        )
    if len(set(support)) != len(support):
        raise ValueError("Support files must not overlap or repeat")
    if (
        not files
        or not tests
        or len(files) != len(set(files))
        or len(tests) != len(set(tests))
    ):
        raise ValueError("Scope and test selection must be nonempty and disjoint")
    for name in files + tests + support:
        if "\\" in name or ".." in Path(name).parts or Path(name).as_posix() != name:
            raise ValueError(
                f"Selected paths must be canonical project-relative paths: {name}"
            )
        path = (root / name).resolve()
        base = (
            root
            if name in support
            else root / ("tests" if name in tests else "src/decoderlab")
        )
        if not path.is_relative_to(base) or path.suffix != ".py" or not path.is_file():
            raise ValueError(f"Invalid selected path: {name}")
        if name in support and Path(name).parts[0] in {
            "src",
            "tests",
            "scripts",
            "configs",
        }:
            raise ValueError(
                "Support files are already captured in standard snapshot folders"
            )
        if name in files and (
            name.startswith("src/decoderlab/cli/")
            or Path(name).name in {"config.py", "config_schema.py"}
        ):
            raise ValueError(
                "CLI/configuration source is outside the correctness mutation scope"
            )
    return files


def snapshot_files(root, support_files=(), *, audit_support=False):
    paths = [
        p
        for folder in ("src", "tests", "scripts", "configs", "schemas")
        for p in (root / folder).rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix in {".py", ".yaml", ".json"}
    ] + [root / "pyproject.toml"]
    paths += [root / name for name in support_files]
    paths += [
        p
        for pattern in ("*requirements*.txt", "*.lock")
        for p in root.glob(pattern)
        if p.is_file() and p.name != ".lock"
    ]
    if audit_support:
        # Native also_copy copies top-level folders. Audit their entire frozen
        # contents, so an added unregistered dependency cannot enter native runs.
        for top in {Path(name).parts[0] for name in support_files}:
            paths.extend(
                p
                for p in (root / top).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            )
    return list(dict.fromkeys(paths))


def setup(
    root,
    work,
    workers=2,
    isolation=None,
    config=None,
    revalidation_pending=False,
    compute="cpu",
    test_selection="all",
    gpu_device=None,
):
    root = Path(root).resolve()
    work = work_path(root, work)
    config = (
        config
        if config is not None
        else json.loads((root / "configs/mutation.json").read_text(encoding="utf-8"))
    )
    files = validate_config(root, config)
    from scripts.mutation.preflight import policy

    test_policy = policy(config, compute)
    if compute not in {"cpu", "cpu+gpu", "gpu"}:
        raise ValueError("Compute must be cpu or cpu+gpu")
    if test_selection not in {"all", "cpu", "gpu"}:
        raise ValueError("Invalid test selection")
    if compute in {"cpu+gpu", "gpu"}:
        if workers != 1 or isolation not in {None, "spawn"}:
            raise ValueError("GPU campaigns require one worker and spawn isolation")
        isolation = "spawn"
    if workers < 1:
        raise ValueError("workers must be positive")
    isolation = isolation or ("spawn" if os.name == "nt" else "forkserver")
    if isolation not in {"spawn", "forkserver"} or (
        os.name == "nt" and isolation != "spawn"
    ):
        raise ValueError("Use spawn on Windows; spawn or forkserver on Linux/WSL")
    identity = environment()
    support = config.get("support_files", [])
    paths = snapshot_files(root, support)
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError("Snapshot paths must be regular project-local files")
    # mkdir without exist_ok is the setup collision/concurrency guard.
    work.mkdir()
    originals = {p.relative_to(root).as_posix(): digest(p) for p in paths}
    for p in paths:
        target = work / p.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    copied = {
        p.relative_to(work).as_posix(): digest(p)
        for p in snapshot_files(work, support, audit_support=True)
    }
    current = {
        p.relative_to(root).as_posix(): digest(p) for p in snapshot_files(root, support)
    }
    if copied != originals or current != originals:
        raise ValueError(
            "Source or tests changed during campaign setup; create a fresh workspace"
        )
    with (work / "tests/conftest.py").open("a", encoding="utf-8") as stream:
        stream.write(
            GUARD if compute == "cpu" else GUARD.split("    def forbid_cuda")[0]
        )
    config_text = '\n[tool.mutmut]\nsource_paths = ["src/decoderlab"]\nalso_copy = ["configs", "scripts"]\nuse_setproctitle = false\nuse_git_change_detection = false\nmutate_only_covered_lines = false\nmax_stack_depth = -1\ntimeout_multiplier = 2.0\ntimeout_constant = 8.0\npytest_add_cli_args = ["-x", "-q", "-p", "no:cacheprovider"]\n'
    config_text += f'process_isolation = "{isolation}"\n'
    config_text = config_text.replace(
        '["configs", "scripts"]',
        json.dumps(
            [
                "configs",
                "scripts",
                *(["schemas"] if (work / "schemas").is_dir() else []),
                *sorted({Path(n).parts[0] for n in support}),
            ]
        ),
    )
    if compute in {"cpu+gpu", "gpu"} or test_selection == "cpu":
        config_text = config_text.replace(
            '["-x", "-q", "-p", "no:cacheprovider"]',
            json.dumps(
                [
                    "-x",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    *(["--run-gpu"] if compute != "cpu" else []),
                    *(
                        ["-m", "gpu"]
                        if test_selection == "gpu"
                        else ["-m", "not gpu"]
                        if test_selection == "cpu"
                        else []
                    ),
                    *("--deselect=" + n for n in test_policy["mutmut_deselect"]),
                ]
            ),
        )
    config_text += "only_mutate = " + json.dumps(files) + "\n"
    config_text += (
        "pytest_add_cli_args_test_selection = " + json.dumps(config["tests"]) + "\n"
    )
    with (work / "pyproject.toml").open("a", encoding="utf-8") as stream:
        stream.write(config_text)
    plan = {
        "tool": "mutmut==" + VERSION,
        "config": config,
        "workers": workers,
        "isolation": isolation,
        "compute": compute,
        "test_selection": test_selection,
        "gpu_device": gpu_device,
        "test_policy": test_policy,
        "environment": identity,
        "source_fingerprints": originals,
        "frozen_fingerprints": {
            p.relative_to(work).as_posix(): digest(p)
            for p in snapshot_files(work, support, audit_support=True)
        },
    }
    if revalidation_pending:
        plan["revalidation_pending"] = True
    (work / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (work / "plan.sha256").write_text(digest(work / "plan.json"), encoding="ascii")
    return plan


def verify(work, check_environment=False):
    if digest(work / "plan.json") != (work / "plan.sha256").read_text(encoding="ascii"):
        raise ValueError("Frozen plan changed; create a fresh workspace")
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    if plan.get("kind") == "staged":
        from scripts.mutation import staged

        return staged.verify(work, plan, check_environment)
    if plan.get("revalidation_pending"):
        raise ValueError("Revalidation staging is incomplete; create a fresh child")
    child = work / "REVALIDATION.json"
    if child.exists() != ("revalidation_sha256" in plan) or (
        child.exists() and digest(child) != plan["revalidation_sha256"]
    ):
        raise ValueError("Revalidation provenance changed")
    actual = {
        p.relative_to(work).as_posix(): digest(p)
        for p in snapshot_files(
            work, plan["config"].get("support_files", []), audit_support=True
        )
    }
    if actual != plan["frozen_fingerprints"]:
        raise ValueError(
            "Frozen workspace changed; preserve it and create a fresh workspace"
        )
    if check_environment and environment() != plan["environment"]:
        raise ValueError(
            "Python/platform/dependencies changed; restore the environment or set up a fresh workspace"
        )
    return plan


@contextmanager
def locked(work):
    """Lock a persistent file; the OS releases ownership even after a hard kill."""
    path = work / ".lock"
    with path.open("a+b") as stream:
        # Windows byte-range locks require a byte, including for old empty files.
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\n")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def acquire():
                return msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                return msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                return fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                return fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

        try:
            acquire()
        except OSError as error:
            raise FileExistsError(
                f"Campaign is locked by another process: {work}. Stop it before resuming."
            ) from error
        try:
            yield
        finally:
            stream.seek(0)
            release()
        # Never unlink: another process may already be waiting on this inode.


def cpu_environment(work):
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="-1",
        DECODERLAB_DDP_CPU="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        DECODERLAB_MUTATION_WORKSPACE=str(work),
    )
    # Replace checkout-specific paths; the pytest guard independently checks origin.
    # Native setup_source_paths inserts mutated paths and removes original source
    # entries. Pre-inserting mutated paths can make it remove them too.
    env["PYTHONPATH"] = ""
    return env


def execution_environment(work):
    """Use the frozen profile; older campaigns remain CPU-only."""
    from scripts.testing import windows_compatibility

    plan = verify(work)
    env = cpu_environment(work)
    env["PYTHONFAULTHANDLER"] = "1"
    env.pop("DECODERLAB_MUTATION_PREFLIGHT", None)
    if plan.get("compute", "cpu") in {"cpu+gpu", "gpu"}:
        env.pop("DECODERLAB_DDP_CPU", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        if plan.get("gpu_device") is not None:
            env["CUDA_VISIBLE_DEVICES"] = plan["gpu_device"]
    compute = "gpu" if plan.get("compute", "cpu") in {"cpu+gpu", "gpu"} else "cpu"
    windows_compatibility.apply_environment(ROOT, env, compute)
    if compute == "cpu" and env.get(windows_compatibility.PIN):
        env.setdefault("DECODERLAB_TEST_PIN_LOG_DIR", str(work / "compatibility"))
    return env


def native_command(work, *arguments):
    entry = work / "scripts/mutation/mutation_native.py"
    legacy = work / "scripts/mutation_native.py"
    # Existing verified snapshots keep their original layout and native cache.
    if not entry.is_file() and legacy.is_file():
        entry = legacy
    return [
        sys.executable,
        str(entry),
        *arguments,
    ]


def export(work, plan):
    from scripts.mutation.mutation_report import render

    environment()
    subprocess.run(
        native_command(work, "export"),
        cwd=work,
        env=execution_environment(work),
        check=True,
    )
    return render(work, plan)


def stop(process):
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
    else:
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                break
            try:
                process.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                continue
        # A reaped leader does not imply that all of its worker processes exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def archive_bytecode(work):
    """Preserve generated caches outside mutmut's also-copy/source folders."""
    work = Path(work).resolve()
    destination = work / ".bytecode" / uuid.uuid4().hex[:8]
    archived = {}
    for folder in ("src", "tests", "scripts", "reproduction", "configs"):
        for path in sorted((work / folder).rglob("__pycache__")):
            if not path.is_dir():
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(work):
                raise ValueError(f"Unsafe generated bytecode path: {path}")
            target = destination / str(len(archived))
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
            archived[target.name] = path.relative_to(work).as_posix()
            (destination / "paths.json").write_text(
                json.dumps(archived), encoding="utf-8"
            )


def execute_native(command, work, log, *, env=None, progress=None):
    archive_bytecode(work)
    process = subprocess.Popen(
        command,
        cwd=work,
        env={
            **(execution_environment(work) if env is None else env),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=os.name != "nt",
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            if progress is not None:
                progress(line)
                continue
            try:
                print(line, end="", flush=True)
            except UnicodeEncodeError:
                encoding = sys.stdout.encoding or "utf-8"
                print(
                    line.encode(encoding, errors="backslashreplace").decode(encoding),
                    end="",
                    flush=True,
                )
        return process.wait()
    except KeyboardInterrupt:
        stop(process)
        return 130
    except Exception:
        stop(process)
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()


def completed(work, plan):
    """Only complete native evidence makes an ordinary campaign a no-op."""
    from scripts.mutation import mutation_report

    state = mutation_report.read(work / "execution.json", {})
    if state.get("state") != "finished" or state.get("native_exit") != 0:
        return False
    rows = mutation_report.inventory(work, plan)
    diffs = mutation_report.read(work / "diffs.json", {})
    return (
        bool(rows)
        and all(row["exit"] is not None for row in rows)
        and {row["key"] for row in rows} == set(diffs)
    )


def run(work, plan, targets=None):
    from scripts.mutation import mutation_report, preflight
    from scripts.mutation.campaigns import write_json

    if plan.get("revalidation_pending"):
        raise ValueError("Revalidation staging is incomplete")
    if (work / "REVALIDATION.json").exists() and targets is None:
        raise ValueError("A revalidation child cannot execute a full campaign")
    if targets is None and completed(work, plan):
        print(
            f"Campaign already completed. Report: {work / 'report/index.html'}",
            flush=True,
        )
        return 0
    if plan.get("compute", "cpu") == "cpu+gpu" and "test_policy" not in plan:
        raise ValueError(
            "GPU campaign predates compiler compatibility policy; preserve it and create a fresh campaign"
        )
    preflight_code = preflight.run(work, plan)
    if preflight_code:
        write_json(
            work / "execution.json",
            {
                "state": "preflight interrupted"
                if preflight_code == 130
                else "preflight failed",
                "native_exit": None,
                "preflight_exit": preflight_code,
                "previous_execution": mutation_report.read(work / "execution.json"),
            },
        )
        mutation_report.render(work, plan)
        return preflight_code
    batches = (
        [None]
        if targets is None
        else [targets[start : start + 100] for start in range(0, len(targets), 100)]
    )
    progress = None
    if targets is not None and plan.get("_progress_scope"):
        from scripts.mutation.mutation_report import targeted_progress

        progress = targeted_progress(work, plan, targets, plan["_progress_scope"])
        progress()
    print(
        f"{plan.get('compute', 'cpu')} | {len(plan['config']['tests'])} test modules | {plan['workers']} workers | {plan['isolation']}",
        flush=True,
    )
    print("Native cache:", work / "mutants", flush=True)
    state, code = "running", None
    record = work / "execution.json"
    write_json(record, {"state": state, "native_exit": code})
    try:
        with (work / "run.log").open("a", encoding="utf-8") as log:
            code = 0
            for index, batch in enumerate(batches):
                command = native_command(
                    work, "run", *(batch or []), "--max-children", str(plan["workers"])
                )
                print(
                    f"Native batch {index + 1}/{len(batches)} | {'full scope' if batch is None else str(len(batch)) + ' selected mutants'}",
                    flush=True,
                )
                if progress is None:
                    code = execute_native(command, work, log)
                else:
                    code = execute_native(command, work, log, progress=progress)
                    progress(force=True)
                if code:
                    break
    finally:
        state = "finished" if code == 0 else "interrupted" if code == 130 else "failed"
        write_json(record, {"state": state, "native_exit": code})
    verify(work, check_environment=True)
    try:
        export(work, plan)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(
            f"Report export failed; native state is preserved: {error}", file=sys.stderr
        )
        if code == 0:
            raise
    return code


def check_baselines(work, plan):
    """Explicit diagnostics outside the frozen campaign; never rerun mutants."""
    from scripts.mutation import staged
    from scripts.mutation.campaigns import store, write_json

    base = store(ROOT) / "baseline-checks"
    destination = base / work.name / ("check-" + uuid.uuid4().hex[:12])
    destination.mkdir(parents=True)
    print("Baseline diagnostics:", destination, flush=True)
    code = 2
    try:
        if plan.get("kind") == "staged":
            for name in ("cpu", "gpu"):
                path, child = staged.phase(work, plan, name)
                with locked(path):
                    staged.baseline(path, child, output=destination)
        else:
            staged.baseline(work, plan, output=destination)
        code = 0
        return code
    except KeyboardInterrupt:
        code = 130
        return code
    finally:
        write_json(
            destination / "result.json",
            {
                "exit": code,
                "campaign": str(work),
                "plan_sha256": digest(work / "plan.json"),
            },
        )
        write_json(base / "latest.json", {"path": str(destination)})


def main(argv=None):
    from scripts.mutation import campaigns, revalidation

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--work",
        type=Path,
        help="Explicit workspace; otherwise use the selected campaign or legacy .mutation",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    setup_parser = commands.add_parser(
        "setup", help="Freeze a new workspace; never overwrite existing state"
    )
    setup_parser.add_argument("--workers", type=int, default=2)
    setup_parser.add_argument("--isolation", choices=("spawn", "forkserver"))
    setup_parser.add_argument("--compute", choices=("cpu", "cpu+gpu"), default="cpu")
    new_parser = commands.add_parser(
        "new", help="Create and select an independent campaign"
    )
    new_parser.add_argument("--name")
    new_parser.add_argument("--workers", type=int)
    new_parser.add_argument(
        "--compute", choices=("cpu", "cpu+gpu", "staged"), default="cpu"
    )
    new_parser.add_argument("--gpu-device", type=int, default=0)
    new_parser.add_argument("--consistency-sample", type=int, default=16)
    select_parser = commands.add_parser(
        "select", help="Remember a campaign for subsequent commands"
    )
    select_parser.add_argument(
        "campaign", help="Campaign ID or project-relative legacy workspace"
    )
    commands.add_parser("status", help="List available campaigns and current selection")
    commands.add_parser(
        "check-baselines",
        help="Explicitly recheck frozen unmutated CPU/GPU baselines; preserve campaign results",
    )
    child_parser = commands.add_parser(
        "revalidate",
        help="Prepare a survivor-only child from the selected completed parent",
    )
    child_parser.add_argument("--name")
    child_parser.add_argument("--prepare-only", action="store_true")
    run_parser = commands.add_parser(
        "run", help="Run all scoped mutations or resume the same native cache"
    )
    run_parser.add_argument("--phase", choices=("all", "cpu", "gpu"), default="all")
    inspect_parser = commands.add_parser(
        "inspect",
        help="View the saved combined report or a phase-specific native browser",
    )
    inspect_parser.add_argument(
        "--phase", choices=("auto", "report", "cpu", "gpu"), default="auto"
    )
    commands.add_parser(
        "report", help="Export a static offline report from native state"
    )
    args = parser.parse_args(argv)
    if (
        args.action
        in {"new", "setup", "run", "revalidate", "inspect", "check-baselines"}
        and not execution_supported()
    ):
        raise ValueError(
            "Mutation execution requires Linux or WSL2. On Windows use Mutation > "
            "Setup Linux environment, then the regular Mutation tasks. Existing "
            "native Windows campaigns are preserved; report/status remain available."
        )
    if args.action == "status":
        chosen = campaigns.selected(ROOT)
        print(
            json.dumps(
                {
                    "selected": str(chosen)
                    if (chosen / "plan.json").is_file()
                    else None,
                    "campaigns": campaigns.inventory(ROOT),
                },
                indent=2,
            )
        )
        return 0
    if args.action == "select":
        work = campaigns.select(ROOT, campaigns.resolve(ROOT, args.campaign))
        print("Selected campaign:", work)
        return 0
    if args.action == "new":
        if args.work is not None:
            parser.error(
                "Use new --name for a managed campaign, or --work with legacy setup"
            )
        work = campaigns.fresh(ROOT, args.name)
        if args.compute == "staged":
            from scripts.mutation import staged

            staged.setup(
                ROOT,
                work,
                args.workers if args.workers is not None else 4,
                args.gpu_device,
                args.consistency_sample,
            )
        else:
            setup(
                ROOT,
                work,
                args.workers if args.workers is not None else 2,
                compute=args.compute,
            )
        campaigns.select(ROOT, work)
        print("Created and selected campaign:", work)
        return 0
    work = (
        work_path(ROOT, args.work)
        if args.work is not None
        else campaigns.selected(ROOT)
    )
    if args.action == "revalidate":
        parent_plan = verify(work)
        if parent_plan.get("kind") == "staged":
            from scripts.mutation import staged_revalidation

            child = campaigns.fresh(ROOT, args.name)
            plan = staged_revalidation.setup(ROOT, work, child)
            campaigns.select(ROOT, child)
            print("Selected revalidation child:", child, flush=True)
            if args.prepare_only:
                return 0
            with locked(child):
                return staged_revalidation.run(child, plan)
        child = campaigns.fresh(ROOT, args.name)
        plan = revalidation.setup(ROOT, work, child)
        campaigns.select(ROOT, child)
        print("Selected revalidation child:", child, flush=True)
        if args.prepare_only:
            return 0
        with locked(child):
            return revalidation.run(child, plan)
    if args.action == "setup":
        setup(ROOT, work, args.workers, args.isolation, compute=args.compute)
        campaigns.select(ROOT, work)
        print("Frozen workspace:", work)
        return 0
    if not (work / "plan.json").is_file():
        raise ValueError(
            "No frozen campaign selected; create a new campaign or select an existing one"
        )
    if args.action == "inspect" and (
        args.phase == "report"
        or (args.phase == "auto" and verify(work).get("kind") == "staged")
    ):
        report = work / "report/index.html"
        if not report.is_file():
            raise ValueError(
                "No saved report yet. Finish a run or export its report first."
            )
        print("Saved report:", report, flush=True)
        if os.environ.get("DECODERLAB_MUTATION_EXPORT_ONLY") != "1":
            import webbrowser

            webbrowser.open(report.as_uri())
        return 0
    with locked(work):
        plan = verify(work, check_environment=args.action != "report")
        if args.action == "check-baselines":
            return check_baselines(work, plan)
        if plan.get("kind") == "staged":
            from scripts.mutation import staged

            if args.action == "run":
                if (work / "REVALIDATION.json").exists():
                    from scripts.mutation import staged_revalidation

                    if args.phase != "all":
                        raise ValueError(
                            "Staged revalidation runs its coordinated phases together"
                        )
                    return staged_revalidation.run(work, plan)
                return staged.run(work, plan, args.phase)
            if args.action == "inspect":
                path, _ = staged.phase(work, plan, args.phase)
                with locked(path):
                    return subprocess.run(
                        native_command(path, "browse"),
                        cwd=path,
                        env=execution_environment(path),
                        check=False,
                    ).returncode
            staged.report(work, plan)
            print("Report:", work / "report/index.html")
            return 0
        if args.action == "run":
            if args.phase != "all":
                raise ValueError("--phase requires a staged campaign")
            return (
                revalidation.run(work, plan)
                if (work / "REVALIDATION.json").exists()
                else run(work, plan)
            )
        if args.action == "inspect":
            if args.phase not in {"auto", "report"}:
                raise ValueError(
                    "CPU/GPU phase browsers require a staged campaign; use the ordinary native browser"
                )
            return subprocess.run(
                native_command(work, "browse"),
                cwd=work,
                env=execution_environment(work),
                check=False,
            ).returncode
        export(work, plan)
        print("Report:", work / "report/index.html")
    return 0


if __name__ == "__main__":
    # Support both direct script execution and namespace imports in regression tests.
    sys.path.insert(0, str(ROOT))
    try:
        raise SystemExit(main())
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        metadata.PackageNotFoundError,
    ) as error:
        print(f"Mutation workflow: {error}", file=sys.stderr)
        if isinstance(error, metadata.PackageNotFoundError):
            print(
                'Install the optional tools with: python -m pip install -e ".[mutation]"',
                file=sys.stderr,
            )
        raise SystemExit(2) from error
