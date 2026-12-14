"""Inline menu, navigation and foreground task execution; no GPU jobs."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import task_runner
from scripts.ui import dev_tools

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("answer", [None, "Cancel", "Confirm cleanup"])
def test_environment_cleanup_launcher_requires_review_token_and_confirmation(
    tmp_path, answer
):
    selection = ("Mutation", "Cleanup Linux environments", "Apply reviewed plan")
    values = dev_tools.task_inputs(
        selection, Prompts(["a" * 32, answer]), tmp_path, Mock()
    )
    if answer != "Confirm cleanup":
        assert values is None
    else:
        assert values == {"cleanup_plan": "a" * 32}
        assert task_runner.interactive_arguments(selection, values)[-2:] == [
            "--cleanup-plan",
            "a" * 32,
        ]


class Prompts:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []

    def select(self, title, choices, default=None):
        self.calls.append((title, choices, default))
        return next(self.answers)

    def text(self, title, default=""):
        return self.select(title, [], default)


def project(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/dev_tools.json").write_text(json.dumps({"groups": {}}))
    return tmp_path


@pytest.mark.parametrize("confirmation", [None, "Cancel", "Confirm overwrite"])
def test_build_overwrite_requires_explicit_launcher_confirmation(
    tmp_path, confirmation
):
    prompts = Prompts(["", "Overwrite matching files", confirmation])
    values = dev_tools.task_inputs(
        ("Build", "Create", "Reproduction bundle"), prompts, tmp_path, Mock()
    )
    if confirmation != "Confirm overwrite":
        assert values is None
    else:
        assert values == {"output_path": "", "overwrite": True}
        args = task_runner.interactive_arguments(
            ("Build", "Create", "Reproduction bundle"), values
        )
        assert args[-1] == "--overwrite"
    preserved = dev_tools.task_inputs(
        ("Build", "Create", "Reproduction bundle"),
        Prompts(["", "Preserve existing files"]),
        tmp_path,
        Mock(),
    )
    assert preserved == {"output_path": ""}


def test_menu_configuration_preserves_registry_and_workspace_shortcuts():
    def leaves(node):
        if node.shortcut:
            return set()
        return (
            {node.selection}
            if not node.children
            else set().union(*(leaves(child) for child in node.children))
        )

    def paths(value, prefix=()):
        return (
            {prefix}
            if not isinstance(value, dict)
            else set().union(
                *(paths(child, (*prefix, label)) for label, child in value.items())
            )
        )

    tree = dev_tools.navigation()
    assert leaves(tree) == paths(task_runner.task_definitions())
    workspace = tree.children[-1]
    assert workspace.label == "VS Code shortcuts"
    assert workspace.children
    assert all(
        node.shortcut is not None and "--menu" not in node.shortcut["task"]["args"]
        for node in workspace.children
    )


@pytest.mark.parametrize(
    "code,status", [(0, "Completed"), (7, "Failed"), (130, "Interrupted")]
)
def test_back_remembers_selection_and_run_reports_actual_result(tmp_path, code, status):
    root = project(tmp_path)
    prompts = Prompts(
        [
            "Quality",
            "Check",
            "Lint",
            "Back",
            None,
            "Check",
            "Lint",
            "Run",
            None,
        ]
    )
    output = Mock()
    execute = Mock(return_value=code)
    tools = dev_tools.DeveloperTools(
        root=root, prompts=prompts, output=output, executor=execute
    )
    assert tools.run() == 0
    execute.assert_called_once_with(
        root,
        [
            sys.executable,
            str(root / "scripts/task_runner.py"),
            "--human",
            "Quality",
            "Check",
            "Lint",
        ],
    )
    check_calls = [
        call for call in prompts.calls if call[0] == "Developer tools / Quality"
    ]
    assert check_calls[1][2] == "Check"
    assert tools.last_exit == code
    assert prompts.calls[-1][0] == "Developer tools"
    assert prompts.calls[-1][2] == "Quality"
    assert len(tools.stack) == 1
    assert any(
        f"{status} | exit {code}" in call.args[0] for call in output.line.call_args_list
    )
    # Cancelled navigation is transient; only the task actually run gets a heading.
    assert (
        sum(
            call.args[0] == "Quality / Check / Lint"
            for call in output.line.call_args_list
        )
        == 1
    )


def test_execution_error_stays_in_menu_and_preserves_full_diagnostics(tmp_path):
    root = project(tmp_path)
    prompts = Prompts(["Quality", "Format", "Run", None])
    output = Mock()
    tools = dev_tools.DeveloperTools(
        root=root,
        prompts=prompts,
        output=output,
        executor=Mock(side_effect=OSError("No executable")),
    )
    assert tools.run() == 0
    assert tools.last_exit == 1
    assert prompts.calls[-1][0] == "Developer tools"
    assert any("No executable" in call.args[0] for call in output.line.call_args_list)
    log = next(root.glob("test-results/tasks/*/diagnostics.log"))
    assert "Traceback" in log.read_text()
    assert "No executable" in log.read_text()
    assert "Diagnostics:" in output.line.call_args.args[0]


@pytest.mark.parametrize("code", [0, 2])
def test_campaign_discovery_preserves_raw_output_and_failure(
    tmp_path, monkeypatch, code
):
    result = subprocess.CompletedProcess(
        [], code, stdout=b'{"campaigns": [{"name": "existing"}]}', stderr=b"diagnostic"
    )
    run = Mock(return_value=result)
    monkeypatch.setattr(dev_tools.subprocess, "run", run)
    assert dev_tools.campaign_choices(tmp_path, Mock()) == (
        [{"name": "existing"}] if not code else []
    )
    log = next(tmp_path.glob("test-results/tasks/*/output.log"))
    assert log.read_bytes().startswith(result.stdout + result.stderr)
    assert run.call_args.args[0][-1] == "status"
    assert run.call_args.kwargs["timeout"] == 45


def test_task_inputs_validate_required_allow_blank_and_cancel(tmp_path, monkeypatch):
    monkeypatch.setattr(dev_tools, "campaign_choices", lambda *args: [])
    output = Mock()
    assert dev_tools.task_inputs(
        ("Mutation", "Select campaign"), Prompts(["", "literal ; id"]), tmp_path, output
    ) == {"campaign": "literal ; id"}
    assert output.line.call_args_list[1].args[1] == "red"
    assert (
        dev_tools.task_inputs(
            ("Mutation", "Select campaign"), Prompts([None]), tmp_path, output
        )
        is None
    )
    assert dev_tools.task_inputs(
        ("Mutation", "Setup Linux environment", "CPU"), Prompts([""]), tmp_path, output
    ) == {"linux_python": ""}


def test_workspace_pick_and_text_are_literal_and_cancel_is_not_execution(tmp_path):
    shortcut = {
        "task": {
            "type": "process",
            "command": "${command:python.interpreterPath}",
            "args": [
                "${workspaceFolder}/run.py",
                "${input:mode}",
                "${input:path}",
                "${input:path}",
            ],
        },
        "inputs": [
            {
                "id": "mode",
                "type": "pickString",
                "options": ["cpu", "gpu"],
                "default": "cpu",
            },
            {"id": "path", "type": "promptString"},
        ],
    }
    prompts = Prompts(["cpu", "a b; $(literal)"])
    assert dev_tools.workspace_command(shortcut, prompts, tmp_path) == [
        sys.executable,
        str(tmp_path) + "/run.py",
        "cpu",
        "a b; $(literal)",
        "a b; $(literal)",
    ]
    assert len(prompts.calls) == 2
    with pytest.raises(InterruptedError):
        dev_tools.workspace_command(shortcut, Prompts([None]), tmp_path)
    shortcut["task"]["command"] = "${command:unsafe}"
    with pytest.raises(ValueError, match="Unsupported"):
        dev_tools.workspace_command(shortcut, Prompts([]), tmp_path)


@pytest.mark.parametrize(
    "keys,default,expected",
    [("\x1b[B\r", "A", "B"), ("\x1b[A\r", "B", "A"), ("\x1b", "B", None)],
)
def test_real_inline_prompt_arrow_keys_escape_and_remembered_default(
    keys, default, expected
):
    pytest.importorskip("InquirerPy")
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        pipe.send_text(keys)
        assert dev_tools.Prompts().select("Menu", ["A", "B"], default) == expected


def test_local_menu_override_does_not_modify_shipped_config(tmp_path):
    root = project(tmp_path)
    before = (root / "configs/dev_tools.json").read_bytes()
    (root / ".vscode").mkdir()
    (root / ".vscode/launcher.json").write_text(
        '{"workspace": "custom.code-workspace"}'
    )
    assert dev_tools.configuration(root)["workspace"] == "custom.code-workspace"
    assert (root / "configs/dev_tools.json").read_bytes() == before


def test_real_input_prompt_escape_and_blank_are_distinct():
    pytest.importorskip("InquirerPy")
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    for keys, expected in [("\r", ""), ("\x1b", None)]:
        with (
            create_pipe_input() as pipe,
            create_app_session(input=pipe, output=DummyOutput()),
        ):
            pipe.send_text(keys)
            assert dev_tools.Prompts().text("Interpreter") == expected


@pytest.mark.parametrize("kind", ["select", "text"])
def test_prompt_is_inline_with_short_escape_timeout(monkeypatch, kind):
    pytest.importorskip("InquirerPy")
    from InquirerPy.containers.instruction import InstructionWindow
    from InquirerPy.prompts.input import InputPrompt
    from InquirerPy.prompts.list import ListPrompt
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    def inspect(prompt):
        application = prompt.application if kind == "select" else prompt._session.app
        assert application.full_screen is False
        assert application.erase_when_done is True
        assert application.ttimeoutlen == 0.1
        assert application.timeoutlen == 0.15
        assert not prompt.instruction
        if kind == "text":
            return "A"
        rows = prompt.application.layout.container.get_children()[0].get_children()
        hint_index = next(
            index
            for index, row in enumerate(rows)
            if isinstance(row, InstructionWindow)
        )
        choices_index = next(
            index
            for index, row in enumerate(rows)
            if getattr(getattr(row, "content", None), "content", None)
            is prompt.content_control
        )
        assert hint_index > choices_index
        return "A"

    monkeypatch.setattr(
        ListPrompt if kind == "select" else InputPrompt, "execute", inspect
    )
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        prompts = dev_tools.Prompts()
        assert (
            prompts.select("Menu", ["A"]) if kind == "select" else prompts.text("Value")
        ) == "A"


@pytest.mark.parametrize("code", [0, 7, 130])
def test_foreground_command_inherits_terminal_without_new_session(
    tmp_path, monkeypatch, code
):
    child = Mock()
    child.wait.return_value = code
    popen = Mock(return_value=child)
    monkeypatch.setattr(dev_tools.subprocess, "Popen", popen)
    command = ["python", "a b;literal"]
    assert dev_tools.run_command(tmp_path, command) == code
    popen.assert_called_once_with(command, cwd=tmp_path)
    child.wait.assert_called_once_with()


@pytest.mark.parametrize("force", [False, True])
def test_interrupt_waits_for_child_before_returning_to_menu(
    tmp_path, monkeypatch, force
):
    child = Mock()
    child.wait.side_effect = (
        [KeyboardInterrupt(), KeyboardInterrupt(), 0]
        if force
        else [KeyboardInterrupt(), 0]
    )
    monkeypatch.setattr(dev_tools.subprocess, "Popen", Mock(return_value=child))
    assert dev_tools.run_command(tmp_path, ["python"]) == 130
    assert child.wait.call_count == (3 if force else 2)
    if force:
        child.terminate.assert_called_once_with()
    else:
        child.terminate.assert_not_called()


def test_real_foreground_command_preserves_cwd_environment_args_and_exit(
    tmp_path, monkeypatch
):
    marker = tmp_path / "result with spaces.json"
    monkeypatch.setenv("DECODERLAB_MENU_PROBE", "inherited")
    before = Path.cwd()
    command = [
        sys.executable,
        "-c",
        "import os,sys,json; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps([os.getcwd(),os.environ['DECODERLAB_MENU_PROBE'],sys.argv[2]])); raise SystemExit(3)",
        str(marker),
        "literal ; argument",
    ]
    assert dev_tools.run_command(tmp_path, command) == 3
    assert json.loads(marker.read_text()) == [
        str(tmp_path),
        "inherited",
        "literal ; argument",
    ]
    assert Path.cwd() == before


@pytest.mark.parametrize(
    "operation", ["inspect-running", "inspect-staged", "revalidate-running"]
)
def test_mutation_menu_explains_availability_before_launch(
    tmp_path, monkeypatch, operation
):
    row = {
        "name": "example",
        "state": "finished" if operation == "inspect-staged" else "running",
        "engine": "staged",
    }
    monkeypatch.setattr(
        dev_tools,
        "campaign_status",
        lambda *_: {"selected": "/linux/example", "campaigns": [row]},
    )
    output = Mock()
    if operation == "revalidate-running":
        assert (
            dev_tools.task_inputs(
                ("Mutation", "Advanced", "Prepare survivor revalidation"),
                Prompts([]),
                tmp_path,
                output,
            )
            is None
        )
        assert "completed parent" in output.line.call_args.args[0]
    else:
        prompts = Prompts(["Combined/saved report"])
        assert dev_tools.task_inputs(
            ("Mutation", "Inspect survivors"), prompts, tmp_path, output
        ) == {"inspect_phase": "report"}
        choices = prompts.calls[0][1]
        assert ("CPU native browser" in choices) == (operation == "inspect-staged")
        assert ("GPU native browser" in choices) == (operation == "inspect-staged")
