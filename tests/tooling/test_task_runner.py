"""Native VS Code pickers resolve safely to the shipped developer commands."""

import itertools
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from scripts import task_runner


@pytest.fixture(autouse=True)
def isolate_personal_task_interpreter(monkeypatch):
    monkeypatch.setattr(task_runner, "load_task_python", lambda: None)


def test_cleanup_task_requires_explicit_reviewed_token(monkeypatch):
    monkeypatch.setattr(task_runner, "missing_tools", lambda _: [])
    execute = Mock(return_value=0)
    monkeypatch.setattr(task_runner, "execute", execute)
    selection = ["Mutation", "Cleanup Linux environments", "Apply reviewed plan"]
    with pytest.raises(SystemExit):
        task_runner.main(selection)
    execute.assert_not_called()
    assert task_runner.main([*selection, "--cleanup-plan", "a" * 32]) == 0
    assert execute.call_args.args[0][0][-2:] == ["--apply", "a" * 32]


def test_menu_launcher_optional_dependency_and_noninteractive_guidance(
    monkeypatch, capsys
):
    from scripts import dev_tools

    monkeypatch.setattr(dev_tools, "find_spec", lambda name: None)
    assert dev_tools.main([]) == 2
    assert ".[dev,ui]" in capsys.readouterr().err
    monkeypatch.setattr(dev_tools, "find_spec", lambda name: object())
    monkeypatch.setattr(dev_tools.sys.stdin, "isatty", lambda: False)
    assert dev_tools.main([]) == 2
    assert "interactive terminal" in capsys.readouterr().err
    with pytest.raises(SystemExit) as result:
        dev_tools.main(["--help"])
    assert result.value.code == 0


def test_menu_inputs_preserve_literal_arguments_and_existing_setters(monkeypatch):
    path = ("Mutation", "Select campaign")
    assert task_runner.interactive_arguments(path, {"campaign": "a b; literal"}) == [
        "--human",
        *path,
        "--campaign",
        "a b; literal",
    ]
    with pytest.raises(ValueError, match="required"):
        task_runner.interactive_arguments(path, {})
    with pytest.raises(ValueError, match="Unknown"):
        task_runner.interactive_arguments(path, {"unexpected": "x"})
    setter = Mock(return_value=0)
    monkeypatch.setattr(task_runner, "configure_task_python", setter)
    arguments = task_runner.interactive_arguments(
        ("Environment", "Set CPU test interpreter"), {"interpreter_path": ""}
    )
    assert task_runner.main(arguments[1:]) == 0
    assert setter.call_args.args == ("",)
    assert setter.call_args.kwargs["key"] == "cpu_python"


def test_all_native_picker_combinations_resolve_to_valid_commands():
    workspace = json.loads((task_runner.ROOT / "decoderlab.code-workspace").read_text())
    inputs = {item["id"]: item for item in workspace["tasks"]["inputs"]}
    referenced = set()
    for task in workspace["tasks"]["tasks"]:
        assert "--human" in task["args"]
        assert task["type"] == "process"
        assert task["command"] == "${command:python.interpreterPath}"
        assert task["options"]["cwd"] == "${workspaceFolder}"
        assert task["args"][0] == "scripts/task_runner.py"
        if "--human" in task["args"]:
            assert task["presentation"]["echo"] is False
        if "--menu" in task["args"]:
            assert task["args"][1:] == ["--human", "--menu"]
            continue
        if "--set-python" in task["args"] or "--set-cpu-python" in task["args"]:
            item = inputs["taskPython"]
            assert item["type"] == "promptString"
            referenced.add("taskPython")
            continue
        ids = [arg[8:-1] for arg in task["args"] if arg.startswith("${input:")]
        referenced.update(ids)
        for id in ids:
            if id in {
                "mutationCampaign",
                "mutationPython",
                "buildOutput",
                "mutationCleanupToken",
            }:
                assert inputs[id]["type"] == "promptString"
            else:
                assert inputs[id]["type"] == "pickString"
                assert inputs[id]["default"] in inputs[id]["options"]
        for values in itertools.product(
            *(inputs[id].get("options", ["example-campaign"]) for id in ids)
        ):
            chosen = dict(zip(ids, values, strict=True))
            selection = [
                chosen[arg[8:-1]] if arg.startswith("${input:") else arg
                for arg in task["args"][1:]
                if arg != "--human"
            ]
            if "--campaign" in selection:
                offset = selection.index("--campaign")
                assert selection[offset + 1] == "example-campaign"
                selection = selection[:offset] + selection[offset + 2 :]
            if "--linux-python" in selection:
                offset = selection.index("--linux-python")
                selection = selection[:offset] + selection[offset + 2 :]
            for flag in ("--output-path", "--inspect-phase", "--cleanup-plan"):
                if flag in selection:
                    offset = selection.index(flag)
                    selection = selection[:offset] + selection[offset + 2 :]
            commands = task_runner.resolve(task_runner.task_definitions(), selection)
            assert commands
            for command in commands:
                assert command[0] == sys.executable
                if command[1] != "-m":
                    assert (task_runner.ROOT / command[1]).is_file()
    assert referenced == set(inputs)
    for operation in ("Enable", "Status", "Disable"):
        assert task_runner.resolve(
            task_runner.task_definitions(),
            ["Tests", "Windows compatibility", operation],
        ) == [
            [
                sys.executable,
                "scripts/testing/windows_compatibility.py",
                operation.lower(),
            ]
        ]
    tests = next(
        t
        for t in workspace["tasks"]["tasks"]
        if t["label"] == "Decoder Lab: Tests: Run suite"
    )
    assert tests["args"][1:] == [
        "--human",
        "Tests",
        "${input:testOperation}",
        "${input:testSuite}",
        "${input:testCompute}",
    ]


@pytest.mark.parametrize("code", [0, 7])
def test_human_dispatch_selects_presentation_without_duplicate_summaries(
    monkeypatch, capsys, code
):
    commands = [[sys.executable, "scripts/check_environment.py", "--device", "cpu"]]
    calls = []
    monkeypatch.setattr(
        task_runner.subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append(command) or subprocess.CompletedProcess(command, code)
        ),
    )
    assert task_runner.execute(commands, human=True) == code
    assert calls == [[*commands[0], "--human"]]
    assert commands[0][-1] == "cpu"
    assert not capsys.readouterr().out


def test_campaign_picker_passes_one_literal_argument(monkeypatch):
    execute = Mock(return_value=0)
    monkeypatch.setattr(task_runner, "execute", execute)
    name = "campaign with spaces; still one argument"
    assert task_runner.main(["--campaign", name, "Mutation", "Select campaign"]) == 0
    assert execute.call_args.args[0] == [
        [sys.executable, "scripts/mutation/mutation_testing.py", "select", name]
    ]
    with pytest.raises(SystemExit):
        task_runner.main(["Mutation", "Select campaign"])


def test_task_override_hands_off_before_dependency_checks(
    monkeypatch, capsys, tmp_path
):
    executable = tmp_path / "python.exe"
    executable.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(task_runner, "load_task_python", lambda: executable)
    monkeypatch.setattr(
        task_runner,
        "missing_tools",
        Mock(side_effect=AssertionError("Wrong interpreter checked dependencies")),
    )
    run = Mock(return_value=subprocess.CompletedProcess([], 7))
    monkeypatch.setattr(task_runner.subprocess, "run", run)
    selection = ["Quality", "Check", "Lint"]
    assert task_runner.main(selection) == 7
    assert run.call_args.args[0] == [
        str(executable),
        str(task_runner.Path(task_runner.__file__).resolve()),
        *selection,
    ]
    assert run.call_args.kwargs == {"cwd": task_runner.ROOT, "check": False}
    assert "Task interpreter override" in capsys.readouterr().out


def test_configure_and_clear_task_python_are_local_and_verified(monkeypatch, tmp_path):
    monkeypatch.setattr(task_runner, "ROOT", tmp_path)
    run = Mock(
        return_value=subprocess.CompletedProcess(
            [], 0, stdout=json.dumps(sys.executable)
        )
    )
    monkeypatch.setattr(task_runner.subprocess, "run", run)
    assert task_runner.configure_task_python(sys.executable) == 0
    path = tmp_path / ".vscode/task-python.json"
    assert json.loads(path.read_text())["python"] == str(
        task_runner.Path(sys.executable).resolve()
    )
    assert run.call_args.kwargs["check"] is True
    assert task_runner.configure_task_python(sys.executable, key="cpu_python") == 0
    settings = json.loads(path.read_text())
    assert settings["cpu_python"] == settings["python"]
    assert task_runner.configure_task_python("") == 0
    assert json.loads(path.read_text())["python"] is None
    assert json.loads(path.read_text())["cpu_python"] == settings["cpu_python"]
    with pytest.raises(ValueError, match="not found"):
        task_runner.configure_task_python(str(tmp_path / "missing.exe"))


def test_dispatch_prints_command_and_preserves_child_failure(monkeypatch, capsys):
    command = [sys.executable, "scripts/check_environment.py", "--device", "cpu"]

    def launch(actual, **kwargs):
        preview = capsys.readouterr().out
        assert task_runner.display(command) in preview
        assert str(task_runner.ROOT) in preview
        assert actual == command and kwargs == {"cwd": task_runner.ROOT, "check": False}
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(task_runner.subprocess, "run", launch)
    assert task_runner.main(["Environment", "Verify", "CPU"]) == 7


@pytest.mark.parametrize(
    "selection",
    [
        [],
        ["Unknown"],
        ["Tests", "Run suite"],
        ["Environment", "Verify", "CPU", "extra"],
    ],
)
def test_incomplete_or_invalid_selections_never_execute(monkeypatch, selection):
    launch = Mock()
    monkeypatch.setattr(task_runner.subprocess, "run", launch)
    with pytest.raises(SystemExit) as error:
        task_runner.main(selection)
    assert error.value.code == 2
    launch.assert_not_called()


def test_sequences_stop_on_failure():
    commands = [[sys.executable, "-V"], [sys.executable, "-m", "ruff", "check", "."]]
    from unittest.mock import patch

    with patch.object(
        task_runner.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(commands[0], 7),
    ) as launch:
        output = []
        assert task_runner.execute(commands, write=output.append) == 7
        launch.assert_called_once_with(commands[0], cwd=task_runner.ROOT, check=False)
        assert any("remaining steps stopped" in line for line in output)


def test_human_generic_commands_stop_at_real_failure(monkeypatch):
    from scripts import console_output

    present = Mock(return_value=7)
    monkeypatch.setattr(console_output, "human_command", present)
    commands = [
        [sys.executable, "-m", "ruff", "check", "."],
        [sys.executable, "scripts/packaging/build_release.py"],
    ]
    assert task_runner.execute(commands, human=True) == 7
    assert present.call_count == 1
    assert present.call_args.args[0] == commands[0]


@pytest.mark.parametrize("option", ["--set-python", "--set-cpu-python"])
def test_human_interpreter_setup_captures_probe_without_recursion(monkeypatch, option):
    from scripts import console_output

    present = Mock(return_value=2)
    monkeypatch.setattr(console_output, "human_command", present)
    assert task_runner.main(["--human", option, "missing environment"]) == 2
    command = present.call_args.args[0]
    assert command[-2:] == [option, "missing environment"]
    assert "--human" not in command


def test_human_survivor_browser_keeps_interactive_terminal(monkeypatch):
    from scripts import console_output

    capture = Mock()
    monkeypatch.setattr(console_output, "human_command", capture)
    launch = Mock(return_value=subprocess.CompletedProcess([], 3))
    monkeypatch.setattr(task_runner.subprocess, "run", launch)
    command = [sys.executable, "scripts/mutation/mutation_testing.py", "inspect"]
    assert task_runner.execute([command], human=True) == 3
    launch.assert_called_once_with(
        [command[0], "scripts/mutation/wsl.py", "inspect"],
        cwd=task_runner.ROOT,
        check=False,
    )
    capture.assert_not_called()


@pytest.mark.parametrize("code", [0, 1])
def test_setup_prerequisite_phase_inherits_terminal_and_failure_stops_setup(
    monkeypatch, code
):
    from scripts import console_output

    auth = Mock(return_value=subprocess.CompletedProcess([], code))
    monkeypatch.setattr(task_runner.subprocess, "run", auth)
    present = Mock(return_value=0)
    monkeypatch.setattr(console_output, "human_command", present)
    command = [
        sys.executable,
        "scripts/mutation/wsl.py",
        "env-setup",
        "--profile",
        "cpu",
        "--python",
        "/usr/bin/python3.14",
    ]
    assert task_runner.execute([command], human=True) == code
    auth.assert_called_once_with(
        [*command[:2], "prerequisites", *command[3:]], cwd=task_runner.ROOT, check=False
    )
    if code:
        present.assert_not_called()
    else:
        assert present.call_args.args[0] == [*command, "--prerequisites-checked"]


def test_setup_picker_linux_interpreter_is_one_literal_argument(monkeypatch):
    launch = Mock(return_value=0)
    monkeypatch.setattr(task_runner, "execute", launch)
    value = "/home/example/python env/bin/python3"
    assert (
        task_runner.main(
            [
                "--human",
                "--linux-python",
                value,
                "Mutation",
                "Setup Linux environment",
                "CPU",
            ]
        )
        == 0
    )
    assert launch.call_args.args[0][0][-2:] == ["--python", value]
    with pytest.raises(SystemExit):
        task_runner.main(["--linux-python", value, "Mutation", "Status"])


@pytest.mark.parametrize(
    "error,expected", [(OSError("missing interpreter"), 1), (KeyboardInterrupt(), 130)]
)
def test_execution_errors_are_reported_without_continuing(monkeypatch, error, expected):
    launch = Mock(side_effect=error)
    monkeypatch.setattr(task_runner.subprocess, "run", launch)
    assert (
        task_runner.execute(
            [[sys.executable, "-V"], [sys.executable, "-V"]], write=lambda _: None
        )
        == expected
    )
    assert launch.call_count == 1


def test_variants_and_all_checks_dispatch_without_nested_prompts(monkeypatch):
    tree = task_runner.task_definitions()
    for label, tier in {
        "Quick": "quick",
        "Runtime": "core",
        "Tooling": "tooling",
        "All": "full",
    }.items():
        assert task_runner.resolve(tree, ["Tests", "Run suite", label])[0][-2:] == [
            "--tier",
            tier,
        ]
        assert task_runner.resolve(tree, ["Tests", "Preview suite", label])[0][-3:] == [
            "--tier",
            tier,
            "--plan",
        ]
    assert (
        task_runner.resolve(tree, ["Tests", "Preview suite", "All"])[0][-1] == "--plan"
    )
    from tests.categories import discover_modules

    expected_types = {
        "Unit": "unit",
        "Integration": "integration",
        "End-to-end": "e2e",
        "CLI": "cli",
        "Numerical": "numerical",
        "Resilience": "resilience",
        "Packaging": "packaging",
        "Tooling": "tooling",
    }
    assert set(tree["Tests"]["Run by type"]) == set(expected_types)
    assert {
        module.split("/")[0] for module in discover_modules(task_runner.ROOT)
    } == set(expected_types.values())
    for label, directory in expected_types.items():
        command = task_runner.resolve(tree, ["Tests", "Run by type", label])[0]
        assert command[-2:] == ["--type", label]
        assert command[command.index("--compute") + 1] == "cpu"
        assert not any(arg.startswith(("--category", "--cov")) for arg in command)
        assert (task_runner.ROOT / "tests" / directory).is_dir()
        for choice, mode in {
            "CPU only": "cpu",
            "GPU only": "gpu",
            "CPU + GPU": "cpu+gpu",
        }.items():
            selected = task_runner.resolve(
                tree, ["Tests", "Run by type", label, choice]
            )[0]
            assert selected[selected.index("--compute") + 1] == mode
    all_checks = task_runner.resolve(tree, ["Quality", "Check", "All"])
    assert len(all_checks) == 5
    assert all("--run-gpu" not in c for c in all_checks)
    assert all("format" not in c or "--check" in c for c in all_checks)
    launch = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(task_runner.subprocess, "run", launch)
    assert task_runner.execute(all_checks, write=lambda _: None) == 0
    assert [call.args[0] for call in launch.call_args_list] == all_checks


def test_list_mode_does_not_execute(monkeypatch, capsys):
    launch = Mock()
    monkeypatch.setattr(task_runner.subprocess, "run", launch)
    assert task_runner.main(["--list"]) == 0
    output = capsys.readouterr().out
    assert all(name in output for name in task_runner.task_definitions())
    launch.assert_not_called()


@pytest.mark.parametrize(
    "selection,missing",
    [
        (["Tests", "Run suite", "Quick"], "pytest"),
        (["Quality", "Check", "Lint"], "ruff"),
    ],
)
def test_missing_tools_explain_selected_interpreter_without_launching(
    monkeypatch, capsys, selection, missing
):
    monkeypatch.setattr(task_runner, "find_spec", lambda _: None)
    launch = Mock()
    monkeypatch.setattr(task_runner.subprocess, "run", launch)
    assert task_runner.main(selection) == 2
    error = capsys.readouterr().err
    assert missing in error and sys.executable in error
    assert "Python: Select Interpreter" in error and ".[dev]" in error
    launch.assert_not_called()


def test_dependency_preflight_distinguishes_plans_and_coverage(monkeypatch):
    monkeypatch.setattr(task_runner, "find_spec", lambda _: None)
    tree = task_runner.task_definitions()
    assert (
        task_runner.missing_tools(
            task_runner.resolve(tree, ["Tests", "Preview suite", "Quick"])
        )
        == []
    )
    assert task_runner.missing_tools(
        task_runner.resolve(tree, ["Coverage", "Generate", "CPU only"])
    ) == ["coverage", "pytest", "pytest_cov"]
    assert (
        task_runner.missing_tools(
            task_runner.resolve(tree, ["Coverage", "Rebuild latest coverage report"])
        )
        == []
    )
    monkeypatch.setattr(task_runner, "find_spec", lambda _: object())
    assert (
        task_runner.missing_tools(
            task_runner.resolve(tree, ["Quality", "Check", "All"])
        )
        == []
    )


def test_real_picker_selection_executes_only_the_safe_test_preview():
    result = subprocess.run(
        [
            sys.executable,
            str(task_runner.ROOT / "scripts/task_runner.py"),
            "Tests",
            "Preview suite",
            "Quick",
        ],
        cwd=task_runner.ROOT,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"quick"' in result.stdout and '"cpu_only": true' in result.stdout


@pytest.mark.parametrize(
    "variant,flag",
    [("Source distribution", "--outdir"), ("Reproduction bundle", "--output")],
)
def test_build_output_override_is_a_literal_backend_argument(
    monkeypatch, variant, flag
):
    monkeypatch.setattr(task_runner, "missing_tools", lambda _: [])
    execute = Mock(return_value=0)
    monkeypatch.setattr(task_runner, "execute", execute)
    assert (
        task_runner.main(
            [
                "Build",
                "Create",
                variant,
                "--output-path",
                "some path ; literal",
                "--overwrite",
            ]
        )
        == 0
    )
    assert execute.call_args.args[0][0][-3:] == [
        flag,
        "some path ; literal",
        "--overwrite",
    ]
