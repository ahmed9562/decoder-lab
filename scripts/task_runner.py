"""Dispatch preset developer commands chosen by native VS Code task pickers."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_task_python():
    path = ROOT / ".vscode/task-python.json"
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))["python"]
    if value is None:
        return None
    executable = Path(value)
    if not executable.is_file():
        raise ValueError(
            "Configured task interpreter no longer exists; use Environment: Set task interpreter"
        )
    return executable


def configure_task_python(value, *, key="python"):
    executable = None
    if value.strip():
        candidate = Path(value.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if candidate.is_dir():
            candidate = candidate / (
                "Scripts/python.exe" if os.name == "nt" else "bin/python"
            )
        if not candidate.is_file():
            raise ValueError(f"Python interpreter not found: {candidate}")
        probe = subprocess.run(
            [
                str(candidate),
                "-c",
                "import json,sys; print(json.dumps(sys.executable))",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        executable = str(Path(json.loads(probe.stdout)).resolve())
    path = ROOT / ".vscode/task-python.json"
    path.parent.mkdir(exist_ok=True)
    settings: dict = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"python": None}
    )
    settings[key] = executable
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(
        "CPU test interpreter:" if key == "cpu_python" else "Task interpreter:",
        executable or "Default interpreter (override cleared)",
    )
    return 0


def task_definitions():
    from tests.execution import TEST_TYPES

    def command(*args):
        return [[sys.executable, *args]]

    runner = "scripts/testing/run_cpu_regression.py"
    strict = ["-q", "-W", "error", "-p", "no:cacheprovider"]
    lint = command("-m", "ruff", "check", ".")
    formatting = command("-m", "ruff", "format", "--check", ".")
    types = command(
        "-m", "pyright", "--project", "pyproject.toml", "--pythonpath", sys.executable
    )
    coverage = command(runner, "--explicit-cpu-mode", "--coverage", *strict)
    hidden = command(runner, *strict)
    suites = {"Quick": "quick", "Runtime": "core", "Tooling": "tooling", "All": "full"}
    managed = "scripts/testing/run_tests.py"
    compute = {"CPU only": "cpu", "GPU only": "gpu", "CPU + GPU": "cpu+gpu"}
    return {
        "Environment": {
            "Set task interpreter": command("scripts/task_runner.py", "--set-python"),
            "Set CPU test interpreter": command(
                "scripts/task_runner.py", "--set-cpu-python"
            ),
            "Verify": {
                name.upper(): command("scripts/check_environment.py", "--device", name)
                for name in ("cpu", "cuda")
            },
        },
        "Tests": {
            "Windows compatibility": {
                name.capitalize(): command(
                    "scripts/testing/windows_compatibility.py", name
                )
                for name in ("enable", "status", "disable")
            },
            "Run suite": {
                label: {
                    name: command(managed, "--compute", mode, "--tier", tier)
                    for name, mode in compute.items()
                }
                for label, tier in suites.items()
            },
            "Preview suite": {
                label: {
                    name: command(managed, "--compute", mode, "--tier", tier, "--plan")
                    for name, mode in compute.items()
                }
                for label, tier in suites.items()
            },
            "Rebuild latest report": command(managed, "--render-latest"),
            "Run by type": {
                label: {
                    name: command(managed, "--compute", mode, "--type", label)
                    for name, mode in compute.items()
                }
                for label, directory in TEST_TYPES.items()
            },
        },
        "Coverage": {
            "Generate": {
                name: command(
                    managed, "--tier", "full", "--compute", mode, "--coverage"
                )
                for name, mode in compute.items()
                if mode != "gpu"
            },
            "Rebuild latest coverage report": command(
                managed, "--render-latest-coverage"
            ),
        },
        "Quality": {
            "Check": {
                "Lint": lint,
                "Formatting": formatting,
                "Types": types,
                "All": lint + formatting + types + coverage + hidden,
            },
            "Format": command("-m", "ruff", "format", "."),
        },
        "Build": {
            "Create": {
                "Source distribution": command(
                    "scripts/packaging/build_release.py", "--sdist"
                ),
                "Wheel": command("scripts/packaging/build_release.py", "--wheel"),
                "Source and wheel": command("scripts/packaging/build_release.py"),
                "Reproduction bundle": command(
                    "scripts/packaging/build_reproduction_bundle.py"
                ),
                "Repository ZIP (committed Git tree)": command(
                    "scripts/packaging/build_release.py", "--repository-zip"
                ),
            }
        },
        "Mutation": {
            "Setup Linux environment": {
                "CPU": command(
                    "scripts/mutation/wsl.py", "env-setup", "--profile", "cpu"
                ),
                "CUDA 12.6": command(
                    "scripts/mutation/wsl.py", "env-setup", "--profile", "cuda"
                ),
            },
            "Linux environment status": command(
                "scripts/mutation/wsl.py", "env-status"
            ),
            "Cleanup Linux environments": {
                "Preview": command("scripts/mutation/wsl.py", "env-cleanup"),
                "Apply reviewed plan": command(
                    "scripts/mutation/wsl.py", "env-cleanup"
                ),
            },
            "New campaign": {
                "4 CPU workers + serial GPU": command(
                    "scripts/mutation/mutation_testing.py",
                    "new",
                    "--compute",
                    "staged",
                    "--workers",
                    "4",
                ),
                **{
                    f"{count} worker" + ("s" if count != 1 else ""): command(
                        "scripts/mutation/mutation_testing.py",
                        "new",
                        "--workers",
                        str(count),
                    )
                    for count in (2, 1, 4)
                },
            },
            "Select campaign": command(
                "scripts/mutation/mutation_testing.py", "select"
            ),
            "Status": command("scripts/mutation/mutation_testing.py", "status"),
            "Run or resume": command("scripts/mutation/mutation_testing.py", "run"),
            "Inspect survivors": command(
                "scripts/mutation/mutation_testing.py", "inspect"
            ),
            "Export report": command("scripts/mutation/mutation_testing.py", "report"),
            "Advanced": {
                "Check frozen baselines": command(
                    "scripts/mutation/mutation_testing.py", "check-baselines"
                ),
                "Prepare survivor revalidation": command(
                    "scripts/mutation/mutation_testing.py",
                    "revalidate",
                    "--prepare-only",
                ),
            },
        },
    }


def display(command):
    # Quoting is for preview only; execution always receives a list, never a shell.
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


class ParameterSpec(TypedDict):
    name: str
    label: str
    flag: str
    required: bool
    hint: str


def parameter_specs(selection) -> tuple[ParameterSpec, ...]:
    """Extra inputs for guided frontends; execution remains in main()."""
    path = tuple(selection)
    if path == ("Mutation", "Cleanup Linux environments", "Apply reviewed plan"):
        return (
            {
                "name": "cleanup_plan",
                "label": "Cleanup preview token",
                "flag": "--cleanup-plan",
                "required": True,
                "hint": "Paste the token from Environment > Cleanup > Preview. Only still-unused environments can be removed.",
            },
        )
    if path[:2] == ("Build", "Create"):
        return (
            {
                "name": "output_path",
                "label": "Output directory"
                if path[-1] != "Reproduction bundle"
                else "Output ZIP path",
                "flag": "--output-path",
                "required": False,
                "hint": "Blank uses the default. Choose a fresh path to preserve existing outputs.",
            },
        )
    if path == ("Mutation", "Inspect survivors"):
        return (
            {
                "name": "inspect_phase",
                "label": "Inspection",
                "flag": "--inspect-phase",
                "required": False,
                "hint": "auto: ordinary browser or staged combined report; report/cpu/gpu select explicitly",
            },
        )
    if path == ("Mutation", "Select campaign"):
        return (
            {
                "name": "campaign",
                "label": "Campaign ID",
                "flag": "--campaign",
                "required": True,
                "hint": "Choose an existing campaign or enter its ID",
            },
        )
    if path[:2] == ("Mutation", "Setup Linux environment"):
        return (
            {
                "name": "linux_python",
                "label": "Linux Python executable",
                "flag": "--linux-python",
                "required": False,
                "hint": "Blank reuses the saved/default Linux interpreter",
            },
        )
    if path in {
        ("Environment", "Set task interpreter"),
        ("Environment", "Set CPU test interpreter"),
    }:
        return (
            {
                "name": "interpreter_path",
                "label": "Python environment or executable",
                "flag": "--interpreter-path",
                "required": False,
                "hint": "Blank clears the saved override",
            },
        )
    return ()


def interactive_arguments(selection, values):
    values = dict(values)
    overwrite = values.pop("overwrite", False)
    specs = parameter_specs(selection)
    if set(values) - {spec["name"] for spec in specs}:
        raise ValueError("Unknown task input")
    arguments = ["--human", *selection]
    for spec in specs:
        value = values.get(spec["name"], "")
        if spec["required"] and not value.strip():
            raise ValueError(spec["label"] + " is required")
        arguments += [spec["flag"], value]
    if overwrite:
        if tuple(selection[:2]) != ("Build", "Create"):
            raise ValueError("Overwrite is only valid for Build > Create")
        arguments.append("--overwrite")
    return arguments


def execute(commands, write=print, *, human=False):
    for command in commands:
        if command[1:2] == ["scripts/mutation/mutation_testing.py"]:
            command = [command[0], "scripts/mutation/wsl.py", *command[2:]]
        if (
            human
            and command[1:2]
            in (
                ["scripts/testing/run_tests.py"],
                ["scripts/check_environment.py"],
                ["scripts/testing/windows_compatibility.py"],
            )
            and "--plan" not in command
        ):
            command = [*command, "--human"]
        try:
            if command[1:3] == ["scripts/mutation/wsl.py", "env-setup"]:
                # This phase must inherit the terminal so sudo never prompts inside a captured pipe.
                preflight = [*command[:2], "prerequisites", *command[3:]]
                code = subprocess.run(preflight, cwd=ROOT, check=False).returncode
                if code:
                    return code
                command = [*command, "--prerequisites-checked"]
            if human and "--human" not in command and "--plan" not in command:
                from scripts.console_output import Console, human_command

                if command[1:2] in (
                    ["scripts/mutation/mutation_testing.py"],
                    ["scripts/mutation/wsl.py"],
                ) and command[2:3] == ["inspect"]:
                    # mutmut browse is interactive: preserve its terminal and input.
                    Console().line(
                        "INFO",
                        "Opening mutation inspection; native campaign caches remain authoritative",
                    )
                    result = subprocess.run(command, cwd=ROOT, check=False)
                    Console().line(
                        "PASS" if result.returncode == 0 else "FAIL",
                        f"Mutation inspection | exit {result.returncode}",
                    )
                else:
                    label = (
                        {
                            "ruff": "Formatting" if "format" in command else "Lint",
                            "pyright": "Type checking",
                        }.get(command[2], command[2])
                        if command[1] == "-m"
                        else {
                            "build_release": "Build distribution",
                            "build_reproduction_bundle": "Build reproduction bundle",
                            "mutation_testing": "Mutation | " + command[2]
                            if len(command) > 2
                            else "Mutation",
                            "wsl": "Mutation | " + command[2]
                            if len(command) > 2
                            else "Mutation",
                            "run_cpu_regression": "CPU regression",
                        }.get(
                            Path(command[1]).stem,
                            Path(command[1]).stem.replace("_", " "),
                        )
                    )
                    code = human_command(command, ROOT, label)
                    if code:
                        return code
                    continue
            else:
                result = subprocess.run(command, cwd=ROOT, check=False)
        except KeyboardInterrupt:
            if human:
                from scripts.console_output import Console

                Console().line("WARN", "Task interrupted")
                return 130
            write("Interrupted.")
            return 130
        except OSError as error:
            if human:
                import traceback

                from scripts.console_output import Console, task_directory

                log = task_directory(ROOT) / "diagnostics.log"
                log.write_text(traceback.format_exc(), encoding="utf-8")
                console = Console()
                console.line("FAIL", f"Could not start task: {error}")
                console.artifact("Diagnostics", log, ROOT)
                return 1
            write(f"Could not start command: {error}")
            return 1
        if result.returncode:
            if human:
                return result.returncode
            write(
                f"Command failed with exit status {result.returncode}; remaining steps stopped."
            )
            return result.returncode
    if not human:
        write("Completed successfully.")
    return 0


def print_tree(tree, write=print, prefix=""):
    for label, child in tree.items():
        write(prefix + label)
        if isinstance(child, dict):
            print_tree(child, write, prefix + "  ")


def resolve(tree, selection):
    node = tree
    for label in selection:
        if not isinstance(node, dict) or label not in node:
            raise ValueError("Unknown task selection: " + " > ".join(selection))
        node = node[label]
    if isinstance(node, dict) and "CPU only" in node:
        node = node["CPU only"]
    if not selection or isinstance(node, dict):
        raise ValueError("Select a complete operation/configuration path")
    return node


def missing_tools(commands):
    required = set()
    for command in commands:
        if command[1:2] == ["-m"] and command[2] in {"ruff", "pyright"}:
            required.add(command[2])
        elif (
            command[1:2]
            in (
                ["scripts/testing/run_cpu_regression.py"],
                ["scripts/testing/run_tests.py"],
            )
            and "--plan" not in command
            and "--render-coverage-dashboard" not in command
            and "--render-latest" not in command
            and "--render-latest-coverage" not in command
        ):
            required.add("pytest")
            if any(arg.startswith("--coverage") for arg in command):
                required.update({"coverage", "pytest_cov"})
    return sorted(module for module in required if find_spec(module) is None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "selection", nargs="*", help="Preset path supplied by VS Code pickers"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available operation/configuration paths",
    )
    parser.add_argument(
        "--set-python",
        help="Save a task-only Python executable/environment path; blank clears it",
    )
    parser.add_argument(
        "--set-cpu-python",
        help="Optional CPU-test interpreter; blank reuses the task interpreter",
    )
    parser.add_argument(
        "--campaign", help="Campaign ID/path for the native Select campaign task"
    )
    parser.add_argument(
        "--cleanup-plan",
        help="Explicit confirmation: apply this saved environment cleanup preview",
    )
    parser.add_argument(
        "--linux-python", help="Installed Linux Python override for mutation setup"
    )
    parser.add_argument(
        "--interpreter-path",
        help="Path or blank reset for Environment interpreter operations",
    )
    parser.add_argument(
        "--menu",
        action="store_true",
        help="Open the optional inline developer tools menu",
    )
    parser.add_argument(
        "--output-path",
        help="Optional fresh build output directory or reproduction ZIP path",
    )
    parser.add_argument(
        "--inspect-phase",
        choices=("auto", "report", "cpu", "gpu"),
        help="Mutation inspection view",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Use compact output for selected developer tasks",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace matching build artifacts",
    )
    args = parser.parse_args(argv)
    setters = {
        ("Environment", "Set task interpreter"): "set_python",
        ("Environment", "Set CPU test interpreter"): "set_cpu_python",
    }
    if tuple(args.selection) in setters:
        if args.interpreter_path is None:
            parser.error(
                "Provide --interpreter-path; use an empty value to clear the override"
            )
        setattr(args, setters[tuple(args.selection)], args.interpreter_path)
    elif args.interpreter_path is not None:
        parser.error(
            "--interpreter-path is only valid for Environment interpreter operations"
        )
    if args.human and (args.set_cpu_python is not None or args.set_python is not None):
        from scripts.console_output import human_command

        cpu = args.set_cpu_python is not None
        return human_command(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--set-cpu-python" if cpu else "--set-python",
                args.set_cpu_python if cpu else args.set_python,
            ],
            ROOT,
            "Set CPU test interpreter" if cpu else "Set task interpreter",
        )
    if args.set_cpu_python is not None:
        try:
            return configure_task_python(args.set_cpu_python, key="cpu_python")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
    if args.set_python is not None:
        try:
            return configure_task_python(args.set_python)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
    try:
        task_python = load_task_python()
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if task_python is not None and os.path.normcase(
        str(task_python.resolve())
    ) != os.path.normcase(str(Path(sys.executable).resolve())):
        if args.human:
            from scripts.console_output import Console

            Console().line(
                "INFO",
                "Using configured task interpreter: " + task_python.parent.parent.name,
            )
        else:
            print("Task interpreter override:", task_python, flush=True)
        # Re-enter before dependency checks or runtime imports. No shell is used.
        return subprocess.run(
            [
                str(task_python),
                str(Path(__file__).resolve()),
                *(sys.argv[1:] if argv is None else argv),
            ],
            cwd=ROOT,
            check=False,
        ).returncode
    if args.menu:
        if (
            args.selection
            or args.list
            or args.campaign is not None
            or args.linux_python is not None
            or args.output_path is not None
            or args.inspect_phase is not None
            or args.overwrite
            or args.cleanup_plan is not None
        ):
            parser.error("--menu cannot be combined with a command selection")
        from scripts.dev_tools import main as menu_main

        return menu_main([])
    tree = task_definitions()
    if args.list:
        print_tree(tree)
        return 0
    try:
        commands = resolve(tree, args.selection)
    except ValueError as error:
        parser.error(str(error))
    if args.selection == ["Mutation", "Select campaign"]:
        if not args.campaign:
            parser.error(
                "Enter a campaign ID/path; Mutation > Status lists available campaigns"
            )
        commands = [commands[0] + [args.campaign]]
    elif args.campaign is not None:
        parser.error("--campaign is only valid for Mutation > Select campaign")
    if args.linux_python is not None:
        if args.selection[:2] != ["Mutation", "Setup Linux environment"]:
            parser.error(
                "--linux-python is only valid for Mutation > Setup Linux environment"
            )
        commands = [commands[0] + ["--python", args.linux_python]]
    if args.output_path is not None:
        if args.selection[:2] != ["Build", "Create"]:
            parser.error("--output-path is only valid for Build > Create")
        if args.output_path:
            flag = (
                "--output"
                if args.selection[-1] == "Reproduction bundle"
                else "--outdir"
            )
            commands = [command + [flag, args.output_path] for command in commands]
    if args.inspect_phase is not None:
        if args.selection != ["Mutation", "Inspect survivors"]:
            parser.error(
                "--inspect-phase is only valid for Mutation > Inspect survivors"
            )
        commands = [commands[0] + ["--phase", args.inspect_phase]]
    if args.overwrite:
        if args.selection[:2] != ["Build", "Create"]:
            parser.error("--overwrite is only valid for Build > Create")
        commands = [command + ["--overwrite"] for command in commands]
    if args.selection == [
        "Mutation",
        "Cleanup Linux environments",
        "Apply reviewed plan",
    ]:
        if not args.cleanup_plan:
            parser.error(
                "Preview environment cleanup first, then supply --cleanup-plan TOKEN to confirm"
            )
        commands = [commands[0] + ["--apply", args.cleanup_plan]]
    elif args.cleanup_plan is not None:
        parser.error(
            "--cleanup-plan is only valid for environment cleanup > Apply reviewed plan"
        )
    if not args.human:
        print("Python:", sys.executable, flush=True)
        print("Working directory:", ROOT, flush=True)
        for command in commands:
            print("  " + display(command), flush=True)
    missing = missing_tools(commands)
    if missing:
        if args.human:
            from scripts.console_output import Console

            console = Console()
            console.line("FAIL", "Missing tools: " + ", ".join(missing))
            console.line("INFO", "Selected Python: " + sys.executable)
            console.line(
                "INFO",
                'Select the intended task interpreter and install ".[dev]" there.',
            )
            return 2
        print(
            "Cannot run this task; missing tools: " + ", ".join(missing),
            file=sys.stderr,
        )
        print("Selected Python: " + sys.executable, file=sys.stderr)
        print(
            "In VS Code, run Python: Select Interpreter and select the environment "
            "where you installed the project (for example .venv or venv). "
            "Activating another terminal does not change the task interpreter.",
            file=sys.stderr,
        )
        print(
            "If VS Code keeps returning another Python, use Decoder Lab: Environment: Set task interpreter.",
            file=sys.stderr,
        )
        print(
            "If development tools are not installed there, run "
            'python -m pip install -e ".[dev]" in that intended environment.',
            file=sys.stderr,
        )
        return 2
    return execute(commands, human=True) if args.human else execute(commands)


if __name__ == "__main__":
    from scripts.console_output import cli

    raise SystemExit(cli(main, ROOT, "Task"))
