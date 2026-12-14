"""Run Windows mutation tasks in WSL2; keep Linux state and export reader reports."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
import uuid
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def interruptible_command(
    command, *, cwd, env=None, cancel_file=None, request_cancel=None
):
    """Reap the controller before exporting; Windows requests Linux-side cleanup."""
    linux = sys.platform == "linux"
    group_signal = getattr(os, "killpg", None)
    process = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=linux)
    interrupted = False
    try:
        while True:
            try:
                if cancel_file is not None and cancel_file.exists():
                    raise KeyboardInterrupt
                code = process.wait(timeout=0.25)
                return 130 if code in {-signal.SIGINT, 130} else code
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        interrupted = True
        print(
            "Mutation interrupted: stopping children and saving partial results...",
            flush=True,
        )
        if request_cancel is not None:
            request_cancel()
        if linux:
            assert group_signal is not None
            try:
                group_signal(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        # Ignore repeated Ctrl+C while cleanup/export completes; escalation is bounded.
        for timeout, signum in (
            (45, signal.SIGTERM),
            (10, getattr(signal, "SIGKILL", 9)),
        ):
            try:
                while True:
                    try:
                        process.wait(timeout=timeout)
                        return 130
                    except KeyboardInterrupt:
                        continue
            except subprocess.TimeoutExpired:
                print(
                    "Mutation cleanup exceeded its grace period; escalating shutdown.",
                    flush=True,
                )
                if linux:
                    assert group_signal is not None
                    try:
                        group_signal(process.pid, signum)
                    except ProcessLookupError:
                        pass
                elif signum == signal.SIGTERM:
                    process.terminate()
                else:
                    process.kill()
        process.wait()
        return 130
    finally:
        if interrupted:
            print(
                "Mutation execution interrupted; completed native outcomes are preserved.",
                flush=True,
            )


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, value):
    from scripts.mutation.campaigns import write_json

    write_json(path, value)


def workspace_for(host):
    key = hashlib.sha256(str(host.resolve()).encode()).hexdigest()[:12]
    return Path.home() / ".local/share/decoderlab-mutation" / key


def freeze_source(host, workspace):
    from scripts.mutation.mutation_testing import digest, snapshot_files

    config = read(host / "configs/mutation.json", {})
    files = snapshot_files(host, config.get("support_files", []), audit_support=True)
    files += [
        p
        for p in (host / "uv.lock", host / "poetry.lock", host / "requirements.txt")
        if p.is_file()
    ]
    files += [
        host / name
        for name in ("README.md", "LICENSE", "MANIFEST.in")
        if (host / name).is_file()
    ]
    records = {p.relative_to(host).as_posix(): digest(p) for p in sorted(set(files))}
    identity = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    target = workspace / "sources" / identity[:16]
    if target.exists():
        if read(target / "snapshot.json") != records or any(
            digest(target / p) != h for p, h in records.items()
        ):
            raise ValueError(
                "Linux source snapshot changed; preserve it and investigate"
            )
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="source-", dir=target.parent))
    for name, expected in records.items():
        source = host / name
        if source.is_symlink() or not source.resolve().is_relative_to(host.resolve()):
            raise ValueError("Source snapshot cannot contain links")
        destination = temporary / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if digest(destination) != expected:
            raise ValueError("Source changed during snapshot; retry after edits finish")
    write(temporary / "snapshot.json", records)
    temporary.rename(target)
    return target


def environment_key(source, profile):
    lockfiles = {
        p.name: p.read_text(encoding="utf-8")
        for p in [
            source / "pyproject.toml",
            *sorted(source.glob("*requirements*.txt")),
            *sorted(source.glob("*.lock")),
        ]
        if p.is_file()
    }
    payload = {
        "python": sys.version,
        "interpreter": os.path.abspath(sys.executable),
        "platform": platform.platform(),
        "profile": profile,
        "declarations": lockfiles,
        "schema": 1,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def system_prerequisites(host):
    """Authenticate on the inherited terminal; capture package output, never credentials."""
    from scripts.console_output import Console, stream_command, task_directory

    console = Console()
    console.line(
        "INFO", f"Linux Python: {platform.python_version()} | {sys.executable}"
    )
    if importlib.util.find_spec("ensurepip") is not None:
        console.line("PASS", "System prerequisites ready")
        return 0
    distribution = platform.freedesktop_os_release().get("ID", "")
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    package = f"python{version}-venv"
    apt = shutil.which("apt-get")
    if distribution not in {"ubuntu", "debian"} or not apt:
        raise ValueError(
            f"Automatic prerequisite installation supports Ubuntu/Debian. Install venv/ensurepip "
            f"support for Linux Python {version} using your distribution's package manager, then retry."
        )
    root = getattr(os, "geteuid", lambda: -1)() == 0
    sudo = shutil.which("sudo") if not root else None
    if not root and not sudo:
        raise ValueError(
            f"sudo is unavailable; an administrator must install {package}"
        )
    directory = task_directory(host)
    log = directory / "output.log"
    log.write_text(
        f"Linux Python: {platform.python_version()} | {sys.executable}\n"
        f"Required system package: {package}\n"
        "Authentication uses the terminal; credentials are not captured.\n",
        encoding="utf-8",
    )
    console.artifact("Live log", log, host)
    console.line("INFO", "System package required: " + package)
    console.line(
        "INFO",
        "Installing prerequisites; sudo prompts appear directly in this terminal",
    )
    commands = [
        [apt, "update"],
        [apt, "install", "-y", "--no-install-recommends", package],
    ]
    write(
        directory / "command.json",
        {"commands": commands, "sudo": bool(sudo), "authentication_logged": False},
    )
    code = 0
    try:
        for command in commands:
            if sudo:
                # Deliberately inherit stdin/stdout/stderr. Never use sudo -S or capture a password.
                with log.open("a", encoding="utf-8") as target:
                    target.write("Requesting interactive sudo authentication\n")
                code = subprocess.run([sudo, "-v"], check=False).returncode
                if code:
                    console.line(
                        "FAIL",
                        "sudo authentication failed or was cancelled; setup stopped",
                    )
                    return code
            native = [sudo, "-n", "--", *command] if sudo else command
            step = directory / (
                "apt-update.log" if command[1] == "update" else "apt-install.log"
            )
            with console.activity("System prerequisites | " + command[1]) as activity:
                code = stream_command(
                    native,
                    dict(os.environ),
                    step,
                    cwd=host,
                    activity=activity,
                    preserve_terminal=True,
                )
            with log.open("a", encoding="utf-8") as target:
                target.write(step.read_text(encoding="utf-8"))
            if code:
                console.line(
                    "FAIL",
                    "System package installation failed; environment setup stopped",
                )
                console.artifact("Full log", log, host)
                return code
        importlib.invalidate_caches()
        if importlib.util.find_spec("ensurepip") is None:
            code = 2
            raise ValueError(
                f"{package} installation did not provide ensurepip for {sys.executable}; check the selected interpreter"
            )
        console.line("PASS", "System prerequisites installed")
        return 0
    except KeyboardInterrupt:
        code = 130
        console.line("WARN", "Prerequisite installation interrupted")
        return code
    except Exception:
        code = code or 2
        with log.open("a", encoding="utf-8") as target:
            target.write(traceback.format_exc())
        raise
    finally:
        with log.open("a", encoding="utf-8") as target:
            target.write(f"Prerequisite phase exit: {code}\n")
        write(
            directory / "result.json",
            {"exit_code": code, "authentication_logged": False},
        )


def ensure_environment(source, workspace, profile):
    print(f"Linux Python: {platform.python_version()} | {sys.executable}", flush=True)
    key = environment_key(source, profile)
    index = workspace / "environments" / (key + ".json")
    existing = read(index)
    if existing:
        try:
            verify_environment(existing)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(
                "Saved environment is not reusable; preserving it and creating a replacement: "
                + str(error),
                flush=True,
            )
        else:
            print("Environment reused:", existing["python"], flush=True)
            return existing
    if importlib.util.find_spec("ensurepip") is None:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise ValueError(
            f"Linux Python {version} is missing venv/pip support. In the WSL terminal run: "
            f"sudo apt-get update && sudo apt-get install python{version}-venv. "
            "Then rerun Mutation > Setup Linux environment. No existing environment or campaign was changed."
        )
    # A failed setup is preserved; a retry uses a fresh directory, never an active env.
    target = workspace / "environments" / (key + "-" + uuid.uuid4().hex[:8])
    print("Creating Linux environment | profile:", profile, flush=True)
    venv.EnvBuilder(with_pip=True).create(target)
    python = target / "bin/python"
    torch_index = "https://download.pytorch.org/whl/" + (
        "cpu" if profile == "cpu" else "cu126"
    )
    subprocess.run(
        [str(python), "-m", "pip", "install", "torch>=2.4", "--index-url", torch_index],
        check=True,
    )
    # Build tooling may create egg-info/build files. Keep the source snapshot immutable.
    with tempfile.TemporaryDirectory(prefix="install-", dir=target.parent) as stage:
        build_source = Path(stage) / "source"
        shutil.copytree(source, build_source)
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                str(build_source) + "[dev,data-prep,mutation]",
            ],
            check=True,
        )
    frozen = subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True)
    value = {
        "python": str(python),
        "source": str(source),
        "profile": profile,
        "python_version": platform.python_version(),
        "base_python": sys.executable,
        "fingerprint": key,
        "packages": frozen,
    }
    write(index, value)
    print("Environment ready:", python, flush=True)
    return value


def verify_environment(value):
    python = Path(value["python"])
    if not python.is_file():
        raise ValueError("Saved Linux environment is missing; rerun environment setup")
    frozen = subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True)
    if frozen != value["packages"]:
        raise ValueError(
            "Linux environment dependencies changed; preserve active campaigns and investigate"
        )


def selected(workspace):
    value = read(workspace / "mutation/selected.json")
    if not value:
        raise ValueError("No Linux campaign selected; create or select one first")
    path = Path(value["workspace"])
    if path.parent != workspace / "mutation/campaigns" or path.is_symlink():
        raise ValueError("Invalid Linux campaign selection")
    return path


def export_reports(workspace, host, campaign, *, controller=None):
    # Reports are immutable exports. Never overwrite historical Windows campaigns.
    report = campaign / "report"
    if not report.is_dir():
        raise ValueError("No report was produced; inspect the Linux campaign logs")
    from scripts.mutation.campaigns import reject_links

    parent = host / "test-results/mutation/reports" / campaign.name
    reject_links(host, parent)
    for path in report.rglob("*"):
        if path.is_symlink():
            raise ValueError("Report contains a link")
    sources = {"report": report}
    for phase in read(campaign / "plan.json", {}).get("phases", {}).values():
        relative = Path(phase["path"]) / "report"
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid phase report path")
        original = campaign / relative
        if original.is_dir():
            reject_links(campaign, original)
            if any(p.is_symlink() for p in original.rglob("*")):
                raise ValueError("Phase report contains a link")
            sources[relative.as_posix()] = original
    execution = read(campaign / "execution.json", {})
    results = read(report / "results.json", {})
    status = (
        "complete"
        if execution.get("state") == "finished"
        and execution.get("exit", execution.get("native_exit")) == 0
        and results.get("complete", True) is True
        else "partial"
    )

    def file_hashes(root):
        hashes = {}
        for prefix in sources:
            folder = root / prefix
            for path in sorted(folder.rglob("*")):
                if path.is_symlink():
                    raise ValueError("Report contains a link")
                if path.is_file():
                    hashes[path.relative_to(root).as_posix()] = hashlib.sha256(
                        path.read_bytes()
                    ).hexdigest()
        return hashes

    hashes = file_hashes(campaign)
    identity = {
        "files": hashes,
        "execution": execution,
        "status": status,
        "campaign": str(campaign.resolve()),
    }
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    destination = parent / (f"export-{status}-" + fingerprint[:20])
    manifest = {"schema": 1, "fingerprint": fingerprint, **identity}

    def validate_existing():
        reject_links(host, destination)
        if (
            read(destination / "EXPORT.json") != manifest
            or file_hashes(destination) != hashes
        ):
            raise ValueError(
                "Existing report export is inconsistent; preserved without overwriting: "
                + str(destination)
            )

    parent.mkdir(parents=True, exist_ok=True)
    reused = destination.exists()
    if reused:
        validate_existing()
    else:
        with tempfile.TemporaryDirectory(prefix=".export-", dir=parent) as temporary:
            staging = Path(temporary) / "snapshot"
            staging.mkdir()
            for prefix, original in sources.items():
                shutil.copytree(original, staging / prefix)
            if (
                file_hashes(staging) != hashes
                or file_hashes(campaign) != hashes
                or read(campaign / "execution.json", {}) != execution
            ):
                raise ValueError(
                    "Report changed during export; retry after report generation finishes"
                )
            write(staging / "EXPORT.json", manifest)
            write(
                staging / "WSL_PROVENANCE.json",
                {
                    "workspace": str(workspace),
                    "campaign": str(campaign),
                    "controller_snapshot": str(controller)
                    if controller is not None
                    else None,
                    "execution": execution,
                    "environment": read(
                        workspace / "campaign-environments" / (campaign.name + ".json")
                    ),
                },
            )
            try:
                staging.rename(destination)
            except OSError:
                if not destination.exists():
                    raise
                validate_existing()
                reused = True
    pointer = {
        "index": (destination / "report/index.html").relative_to(host).as_posix(),
        "fingerprint": fingerprint,
        "status": status,
    }
    write(parent / "latest.json", pointer)
    write(host / "test-results/mutation/reports/latest.json", pointer)
    print(
        "Report:",
        destination / "report/index.html",
        f"| {status} | {'reused' if reused else 'new export'}",
        flush=True,
    )
    return destination


def controller_environment(workspace):
    env = {
        **os.environ,
        "DECODERLAB_MUTATION_STORE": str(workspace / "mutation"),
        "PYTHONPATH": "",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "DECODERLAB_MUTATION_EXPORT_ONLY": "1",
    }
    for key in (
        "PYTHONHOME",
        "DECODERLAB_TEST_PIN_NVIDIA_DLL",
        "DECODERLAB_TEST_PIN_LOG_DIR",
        "DECODERLAB_TEST_CPU_ONLY",
        "DECODERLAB_DDP_CPU",
    ):
        env.pop(key, None)
    return env


def linux_action(
    host,
    workspace,
    action,
    arguments,
    profile,
    *,
    require_wsl=False,
    prerequisites_checked=False,
    cancel_file=None,
):
    if sys.version_info < (3, 10):
        raise ValueError("Linux mutation setup requires Python 3.10 or newer")
    if require_wsl and "wsl2" not in platform.release().lower():
        raise ValueError("Windows mutation tasks require WSL2, not WSL1")
    if action == "prerequisites":
        return system_prerequisites(host)
    if action == "env-setup" and not prerequisites_checked:
        code = system_prerequisites(host)
        if code:
            return code
    workspace = workspace.expanduser().resolve()
    if (
        workspace == host.resolve()
        or workspace.is_relative_to(host.resolve())
        or str(workspace).startswith("/mnt/")
    ):
        raise ValueError(
            "Active mutation storage must be outside the host checkout on the Linux filesystem"
        )
    workspace.mkdir(parents=True, exist_ok=True)
    if action == "env-setup":
        from scripts.mutation.mutation_testing import locked

        with locked(workspace):
            source = freeze_source(host, workspace)
            environment = ensure_environment(source, workspace, profile)
            write(workspace / "environment.json", environment)
        print("Linux workspace:", workspace, flush=True)
        return 0
    if action == "env-status":
        from scripts.mutation.environments import inventory

        value = read(workspace / "environment.json")
        print(json.dumps({**inventory(workspace), "environment": value}, indent=2))
        return 0
    if action == "env-cleanup":
        from scripts.mutation.environments import cleanup
        from scripts.mutation.mutation_testing import locked

        options = argparse.ArgumentParser(
            description="Preview unused environments; --apply TOKEN confirms a saved preview"
        )
        options.add_argument("--apply")
        requested = options.parse_args(arguments)
        with locked(workspace):
            print(json.dumps(cleanup(workspace, requested.apply), indent=2))
        return 0
    arguments = list(arguments)
    created = None
    campaign = None
    if action in {"new", "revalidate"}:
        naming = argparse.ArgumentParser(add_help=False)
        naming.add_argument("--name")
        name, _ = naming.parse_known_args(arguments)
        created = name.name or "campaign-" + uuid.uuid4().hex[:12]
        if not name.name:
            arguments += ["--name", created]
    if action == "new":
        from scripts.mutation.campaigns import reject_links
        from scripts.mutation.mutation_testing import locked

        with locked(workspace):
            assert created is not None
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", created):
                raise ValueError("Invalid campaign name")
            campaign = workspace / "mutation/campaigns" / created
            reject_links(workspace, campaign)
            if campaign.exists():
                raise FileExistsError("Campaign already exists: " + str(campaign))
            source = freeze_source(host, workspace)
            compute = argparse.ArgumentParser(add_help=False)
            compute.add_argument("--compute", default="cpu")
            selected_compute, _ = compute.parse_known_args(arguments)
            previous = read(workspace / "environment.json", {})
            desired = (
                "cuda"
                if selected_compute.compute != "cpu"
                else previous.get("profile", "cpu")
            )
            environment = ensure_environment(source, workspace, desired)
            write(workspace / "environment.json", environment)
            command = [
                environment["python"],
                str(source / "scripts/mutation/mutation_testing.py"),
                action,
                *arguments,
            ]
            code = interruptible_command(
                command,
                cwd=source,
                env=controller_environment(workspace),
                cancel_file=cancel_file,
            )
            assert created is not None
            campaign = workspace / "mutation/campaigns" / created
            if code == 0 or (campaign / "plan.json").exists():
                write(
                    workspace / "campaign-environments" / (created + ".json"),
                    {**environment, "source": str(source)},
                )
            return code
    elif action in {"select", "status"}:
        environment = read(workspace / "environment.json")
        if not environment:
            raise ValueError("Run Mutation > Setup Linux environment first")
        from scripts.mutation.mutation_testing import locked

        with locked(workspace):
            source = freeze_source(host, workspace)
    else:
        campaign = selected(workspace)
        environment = read(
            workspace / "campaign-environments" / (campaign.name + ".json")
        )
        if not environment:
            raise ValueError(
                "Campaign has no Linux environment provenance; it cannot be resumed here"
            )
        # The controller may evolve; campaign source, tests and caches stay frozen.
        from scripts.mutation.mutation_testing import locked

        with locked(workspace):
            source = freeze_source(host, workspace)
    verify_environment(environment)
    env = controller_environment(workspace)
    command = [
        environment["python"],
        str(source / "scripts/mutation/mutation_testing.py"),
        *(
            ["--work", str(campaign)]
            if action in {"run", "report", "inspect", "revalidate", "check-baselines"}
            else []
        ),
        action,
        *arguments,
    ]
    baseline_before = read(workspace / "mutation/baseline-checks/latest.json")
    code = interruptible_command(command, cwd=source, env=env, cancel_file=cancel_file)
    if action == "check-baselines":
        assert campaign is not None
        latest = read(workspace / "mutation/baseline-checks/latest.json")
        if latest and latest != baseline_before:
            from scripts.mutation.campaigns import reject_links

            original = Path(latest["path"])
            reject_links(workspace / "mutation/baseline-checks", original)
            if original.parent.name != campaign.name or read(
                original / "result.json", {}
            ).get("campaign") != str(campaign):
                raise ValueError("Baseline diagnostics belong to a different campaign")
            if any(path.is_symlink() for path in original.rglob("*")):
                raise ValueError("Baseline diagnostics contain a link")
            destination = (
                host / "test-results/mutation/baselines" / campaign.name / original.name
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(original, destination)
            print("Baseline diagnostics:", destination, flush=True)
    if action in {"new", "revalidate"} and (
        code == 0
        or (
            code == 130
            and (
                workspace / "mutation/campaigns" / str(created) / "plan.json"
            ).is_file()
        )
    ):
        assert created is not None
        campaign = workspace / "mutation/campaigns" / created
        write(
            workspace / "campaign-environments" / (campaign.name + ".json"),
            {**environment, "source": str(source)},
        )
    inspection = (
        arguments[arguments.index("--phase") + 1] if "--phase" in arguments else "auto"
    )
    view_report = False
    if action == "inspect":
        assert campaign is not None
        view_report = inspection == "report" or (
            inspection == "auto"
            and read(campaign / "plan.json", {}).get("kind") == "staged"
        )
    if action in {"run", "report", "revalidate"} or view_report:
        assert campaign is not None
        if (campaign / "report/index.html").is_file():
            try:
                export_reports(workspace, host, campaign, controller=source)
            except (OSError, ValueError) as error:
                if code != 130:
                    raise
                print(
                    "Partial report export failed; Linux evidence is retained: "
                    + str(error),
                    file=sys.stderr,
                )
    return code


def transport(host, action, arguments, *, distribution=None, linux_python=None):
    settings = read(host / ".vscode/mutation-wsl.json", {})
    distribution = distribution or settings.get("distribution")
    linux_python = linux_python or settings.get("python") or "python3"
    try:
        if not distribution:
            distribution = subprocess.check_output(
                ["wsl.exe", "--exec", "printenv", "WSL_DISTRO_NAME"],
                encoding="utf-8",
                timeout=30,
            ).strip()
            if not distribution:
                raise ValueError("WSL did not report its distribution name")
        prefix = ["wsl.exe", "--distribution", distribution, "--exec"]
        mapped = subprocess.check_output(
            [*prefix, "wslpath", "-a", "-u", str(host)], encoding="utf-8", timeout=30
        ).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError(
            "WSL is unavailable. Install WSL2 (wsl --install), finish Linux account setup, and ensure python3/python3-venv are installed. Then rerun Setup Linux environment."
        ) from error
    command = [
        *prefix,
        "python3",
        "-u",
        mapped + "/scripts/mutation/wsl.py",
        "--bridge",
        "--host",
        mapped,
        "--cancel-file",
        mapped
        + "/test-results/mutation/control/"
        + (cancel_name := uuid.uuid4().hex + ".cancel"),
        *(
            ["--python", linux_python]
            if action in {"env-setup", "prerequisites"}
            else []
        ),
        action,
        *arguments,
    ]
    pointer = host / "test-results/mutation/reports/latest.json"
    before = read(pointer)
    cancel = host / "test-results/mutation/control" / cancel_name
    cancel.parent.mkdir(parents=True, exist_ok=True)
    code = None
    try:
        code = interruptible_command(
            command,
            cwd=host,
            request_cancel=lambda: cancel.write_text("interrupt\n", encoding="utf-8"),
        )
    finally:
        # A terminated wsl.exe is not proof that Linux has consumed the request.
        # The bridge removes it only after controller cleanup and report export.
        if code != 130:
            cancel.unlink(missing_ok=True)
    after = read(pointer)
    if after and after != before:
        print("Report:", host / after["index"], flush=True)
        if code == 0 and action == "inspect":
            import webbrowser

            report = (host / after["index"]).resolve()
            if not report.is_relative_to(
                (host / "test-results/mutation/reports").resolve()
            ):
                raise ValueError("Unsafe report path")
            webbrowser.open(report.as_uri())
    if code == 0 and action in {"env-setup", "prerequisites"}:
        write(
            host / ".vscode/mutation-wsl.json",
            {**settings, "distribution": distribution, "python": linux_python},
        )
    return code


def validate_interpreter(executable):
    probe = "import json,sys; print(json.dumps({'platform': sys.platform, 'version': list(sys.version_info[:3])}))"
    try:
        value = json.loads(
            subprocess.check_output(
                [executable, "-B", "-c", probe], encoding="utf-8", timeout=30
            )
        )
        valid = value["platform"] == "linux" and tuple(value["version"][:2]) >= (3, 10)
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        TypeError,
        KeyError,
    ) as error:
        raise ValueError(
            f"Not a usable Linux Python 3.10+ interpreter: {executable}"
        ) from error
    if not valid:
        raise ValueError(f"Not a usable Linux Python 3.10+ interpreter: {executable}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cancel-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--host", type=Path, default=ROOT)
    parser.add_argument(
        "--distribution", help="WSL distribution; defaults to WSL's configured default"
    )
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--profile", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--python",
        dest="linux_python",
        help="Installed Linux Python executable; blank reuses the saved/default selection",
    )
    parser.add_argument(
        "--prerequisites-checked", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "action",
        choices=(
            "env-setup",
            "prerequisites",
            "env-status",
            "env-cleanup",
            "new",
            "select",
            "status",
            "run",
            "report",
            "inspect",
            "check-baselines",
            "revalidate",
        ),
    )
    args, remainder = parser.parse_known_args(argv)
    if args.linux_python and args.action not in {"env-setup", "prerequisites"}:
        parser.error(
            "--python is for setup only; existing campaigns use their recorded interpreter"
        )
    if sys.platform == "win32":
        extra = [*remainder]
        if args.action == "env-setup":
            extra += ["--profile", args.profile]
        if args.prerequisites_checked:
            extra += ["--prerequisites-checked"]
        if args.workspace:
            raise ValueError(
                "Configure Linux storage from within WSL; Windows tasks use managed Linux storage"
            )
        return transport(
            args.host,
            args.action,
            extra,
            distribution=args.distribution,
            linux_python=args.linux_python,
        )
    if sys.platform != "linux":
        raise ValueError("Mutation execution requires Linux or WSL2")
    settings = read(args.host / ".vscode/mutation-wsl.json", {})
    requested = (
        (args.linux_python or settings.get("python"))
        if args.action in {"env-setup", "prerequisites", "new"}
        else None
    )
    if requested:
        executable = shutil.which(str(Path(requested).expanduser()))
        if not executable:
            raise ValueError(
                f"Linux interpreter not found: {requested}. Install it first; setup does not add Python repositories or silently change versions."
            )
        if os.path.abspath(executable) != os.path.abspath(sys.executable):
            validate_interpreter(executable)
            return subprocess.run(
                [
                    executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    *(sys.argv[1:] if argv is None else argv),
                ],
                check=False,
            ).returncode
    try:
        code = linux_action(
            args.host.resolve(),
            args.workspace or workspace_for(args.host),
            args.action,
            remainder,
            args.profile,
            require_wsl=args.bridge,
            prerequisites_checked=args.prerequisites_checked,
            cancel_file=args.cancel_file,
        )
    finally:
        if args.cancel_file is not None:
            args.cancel_file.unlink(missing_ok=True)
    if code == 0 and args.action in {"env-setup", "prerequisites"} and not args.bridge:
        write(
            args.host / ".vscode/mutation-wsl.json",
            {**settings, "python": sys.executable},
        )
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Mutation workflow interrupted.", file=sys.stderr)
        raise SystemExit(130) from None
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        if "prerequisites" in sys.argv:
            from scripts.console_output import Console, task_directory

            console = Console()
            log = task_directory(ROOT) / "diagnostics.log"
            log.write_text(traceback.format_exc(), encoding="utf-8")
            console.line("FAIL", "System prerequisites: " + str(error))
            console.artifact("Diagnostics", log, ROOT)
        else:
            print("Mutation workflow:", error, file=sys.stderr)
            traceback.print_exc()
        raise SystemExit(2) from error
