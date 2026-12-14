"""Inline keyboard menus over the existing developer task dispatcher."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from scripts import task_runner
from scripts.console_output import task_directory


@dataclass(frozen=True)
class Node:
    label: str
    selection: tuple[str, ...] = ()
    children: tuple[Node, ...] = ()
    shortcut: dict | None = None


def configuration(root):
    value = json.loads(
        (root / "configs/dev_tools.json").read_text(encoding="utf-8-sig")
    )
    local = root / ".vscode/launcher.json"
    if local.exists():
        value.update(json.loads(local.read_text(encoding="utf-8-sig")))
    return value


def navigation(root=task_runner.ROOT, config=None):
    registry = task_runner.task_definitions()
    config = configuration(root) if config is None else config

    def branch(label, path):
        value = registry
        for key in path:
            value = value[key]
        return Node(
            label,
            tuple(path),
            tuple(branch(name, (*path, name)) for name in value)
            if isinstance(value, dict)
            else (),
        )

    def group(label, value):
        return (
            branch(label, value)
            if isinstance(value, list)
            else Node(
                label,
                children=tuple(group(name, child) for name, child in value.items()),
            )
        )

    nodes = tuple(
        group(name, config["groups"][name])
        if name in config.get("groups", {})
        else branch(name, (name,))
        for name in registry
    )
    workspace = root / config.get("workspace", "decoderlab.code-workspace")
    if workspace.is_file():
        tasks = json.loads(workspace.read_text(encoding="utf-8"))["tasks"]
        shortcuts = tuple(
            Node(
                row["label"].removeprefix("Decoder Lab: "),
                shortcut={"task": row, "inputs": tasks.get("inputs", [])},
            )
            for row in tasks["tasks"]
            if row.get("type") == "process" and "--menu" not in row.get("args", [])
        )
        if shortcuts:
            nodes += (Node("VS Code shortcuts", children=shortcuts),)
    return Node("Developer tools", children=nodes)


class Prompts:
    """InquirerPy supplies inline rendering; no alternate-screen application."""

    def __init__(self):
        from InquirerPy.utils import get_style

        self.style = get_style(
            {
                "questionmark": "#b57bff",
                "answermark": "#55dd88",
                "question": "",
                "answer": "#29d9ed",
                "pointer": "#29d9ed bold",
                "highlighted": "#29d9ed bg:#14252a",
                "instruction": "#808080",
                "long_instruction": "#808080",
            },
            style_override=False,
        )

    def select(self, title, choices, default=None):
        from InquirerPy.prompts.list import ListPrompt

        prompt = ListPrompt(
            message=title,
            choices=choices,
            default=default,
            pointer=">",
            border=False,
            long_instruction="Up/Down move | Enter select | Esc back",
            style=self.style,
            qmark="",
            amark="",
            mandatory=False,
            keybindings={"skip": [{"key": "escape"}]},
        )
        return self._execute(prompt, prompt.application)

    def text(self, title, default=""):
        from InquirerPy.prompts.input import InputPrompt

        prompt = InputPrompt(
            message=title,
            default=default,
            long_instruction="Enter confirm | Esc back",
            style=self.style,
            qmark="",
            amark="",
            mandatory=False,
            keybindings={"skip": [{"key": "escape"}]},
        )
        return self._execute(prompt, prompt._session.app)

    @staticmethod
    def _execute(prompt, application):
        # Erase only this prompt on exit; task output above it stays in scrollback.
        application.erase_when_done = True
        # Keep a short window for split terminal sequences and Alt shortcuts.
        application.ttimeoutlen = 0.1
        application.timeoutlen = 0.15
        return prompt.execute()


class Output:
    def __init__(self):
        from rich.console import Console

        self.console = Console(no_color=bool(os.getenv("NO_COLOR")))

    def line(self, message, style="grey62"):
        self.console.print(message, style=style, markup=False, highlight=False)


def campaign_status(root, output):
    directory = task_directory(root)
    log = directory / "output.log"
    log.touch()
    output.line(f"Listing campaigns (timeout 45s). Log: {log.relative_to(root)}")
    try:
        result = subprocess.run(
            [sys.executable, str(root / "scripts/mutation/wsl.py"), "status"],
            cwd=root,
            capture_output=True,
            check=False,
            timeout=45,
        )
        log.write_bytes(result.stdout + result.stderr)
        if result.returncode:
            raise ValueError("Campaign lookup failed; enter an ID manually")
        return json.loads(result.stdout.decode("utf-8"))
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        with log.open("a", encoding="utf-8") as stream:
            stream.write(traceback.format_exc())
        output.line(f"{error}. Diagnostics: {log.relative_to(root)}", "red")
        return {}


def campaign_choices(root, output):
    return campaign_status(root, output).get("campaigns", [])


def task_inputs(selection, prompts, root, output):
    values = {}
    if tuple(selection) in {
        ("Mutation", "Advanced", "Prepare survivor revalidation"),
        ("Mutation", "Inspect survivors"),
    }:
        status = campaign_status(root, output)
        selected = Path(status.get("selected") or "").name
        row = next(
            (row for row in status.get("campaigns", []) if row["name"] == selected), {}
        )
        if (
            selection[-1] == "Prepare survivor revalidation"
            and row
            and row.get("state") != "finished"
        ):
            output.line(
                "Survivor revalidation requires a completed parent. Finish or resume the selected campaign first.",
                "red",
            )
            return None
        if selection[-1] == "Inspect survivors":
            choices = {"Combined/saved report": "report"}
            if row.get("state") != "running":
                if row.get("engine", row.get("kind")) == "staged":
                    choices.update(
                        {"CPU native browser": "cpu", "GPU native browser": "gpu"}
                    )
                else:
                    choices["Native browser"] = "auto"
            else:
                output.line(
                    "Native browsing is unavailable while running; saved reports can be viewed."
                )
            picked = prompts.select("Inspection", list(choices))
            return None if picked is None else {"inspect_phase": choices[picked]}
    for spec in task_runner.parameter_specs(selection):
        if spec["name"] == "campaign":
            rows = campaign_choices(root, output)
            if rows:
                value = prompts.select(
                    "Campaign", [row["name"] for row in rows] + ["Enter ID manually"]
                )
                if value is None:
                    return None
                if value != "Enter ID manually":
                    values[spec["name"]] = value
                    continue
        while True:
            output.line(spec["hint"])
            value = prompts.text(spec["label"])
            if value is None:
                return None
            if spec["required"] and not value.strip():
                output.line(spec["label"] + " is required", "red")
                continue
            values[spec["name"]] = value
            break
    if tuple(selection) == (
        "Mutation",
        "Cleanup Linux environments",
        "Apply reviewed plan",
    ):
        choice = prompts.select(
            "Remove the unused environments listed in this preview?",
            ["Cancel", "Confirm cleanup"],
            "Cancel",
        )
        if choice != "Confirm cleanup":
            return None
    if tuple(selection[:2]) == ("Build", "Create"):
        choice = prompts.select(
            "Existing build artifacts",
            ["Preserve existing files", "Overwrite matching files"],
            "Preserve existing files",
        )
        if choice is None:
            return None
        if choice == "Overwrite matching files":
            confirm = prompts.select(
                "Replace matching artifacts in the selected output?",
                ["Cancel", "Confirm overwrite"],
                "Cancel",
            )
            if confirm != "Confirm overwrite":
                return None
            values["overwrite"] = True
    return values


def workspace_command(shortcut, prompts, root):
    """Support process tasks and literal pickString/promptString substitutions only."""
    task = shortcut["task"]
    if task.get("type") != "process":
        raise ValueError("Only VS Code process tasks are supported")
    inputs = {item["id"]: item for item in shortcut["inputs"]}
    answers = {}

    def replace(match):
        token = match.group(1)
        if token == "workspaceFolder":
            return str(root)
        if token == "command:python.interpreterPath":
            return sys.executable
        if not token.startswith("input:"):
            raise ValueError(f"Unsupported VS Code substitution: {token}")
        name = token[6:]
        if name not in answers:
            item = inputs[name]
            if item["type"] == "pickString":
                options = [
                    row["value"] if isinstance(row, dict) else row
                    for row in item["options"]
                ]
                value = prompts.select(
                    item.get("description", name), options, item.get("default")
                )
            elif item["type"] == "promptString":
                value = prompts.text(
                    item.get("description", name), item.get("default", "")
                )
            else:
                raise ValueError(f"Unsupported VS Code input type: {item['type']}")
            if value is None:
                raise InterruptedError("Selection cancelled")
            answers[name] = value
        return answers[name]

    cwd = task.get("options", {}).get("cwd", "${workspaceFolder}")
    if re.sub(r"\$\{([^}]+)\}", replace, cwd) != str(root):
        raise ValueError("VS Code shortcuts must use the project working directory")
    return [
        re.sub(r"\$\{([^}]+)\}", replace, part)
        for part in [task["command"], *task.get("args", [])]
    ]


def run_command(root, command):
    """Give the child the current foreground terminal and wait before redrawing."""
    process = subprocess.Popen(command, cwd=root)
    try:
        return process.wait()
    except KeyboardInterrupt:
        print("\nStopping task; Ctrl+C again terminates it.", flush=True)
        try:
            process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
        return 130


class DeveloperTools:
    def __init__(
        self, *, root=task_runner.ROOT, prompts=None, output=None, executor=run_command
    ):
        self.root = root
        self.config = configuration(root)
        self.prompts = prompts or Prompts()
        self.output = output or Output()
        self.executor = executor
        self.stack = [navigation(root, self.config)]
        self.remembered = {}
        self.last_exit = None

    def run(self):
        self.output.line("Decoder Lab", "bold cyan")
        self.output.line(
            "Tasks run here, then return to this menu. Esc goes back; Ctrl+C exits the menu."
        )
        try:
            while True:
                path = tuple(node.label for node in self.stack)
                choices = [node.label for node in self.stack[-1].children]
                picked = self.prompts.select(
                    " / ".join(path), choices, self.remembered.get(path)
                )
                if picked is None:
                    if len(self.stack) == 1:
                        return 0
                    self.stack.pop()
                    continue
                self.remembered[path] = picked
                node = next(
                    node for node in self.stack[-1].children if node.label == picked
                )
                if node.children:
                    self.stack.append(node)
                    continue
                try:
                    if node.shortcut is not None:
                        command = workspace_command(
                            node.shortcut, self.prompts, self.root
                        )
                    else:
                        values = task_inputs(
                            node.selection, self.prompts, self.root, self.output
                        )
                        if values is None:
                            continue
                        arguments = task_runner.interactive_arguments(
                            node.selection, values
                        )
                        command = [
                            sys.executable,
                            str(self.root / "scripts/task_runner.py"),
                            *arguments,
                        ]
                    if (
                        self.prompts.select(
                            " / ".join((*path, picked)), ["Run", "Back"], "Run"
                        )
                        != "Run"
                    ):
                        continue
                    self.output.line(" / ".join((*path[1:], picked)), "#b57bff")
                    started = time.monotonic()
                    code = self.executor(self.root, command)
                    self.last_exit = code
                    status = (
                        "Completed"
                        if code == 0
                        else "Interrupted"
                        if code == 130
                        else "Failed"
                    )
                    self.output.line(
                        f"{status} | exit {code} | {time.monotonic() - started:.1f}s",
                        "green" if code == 0 else "red",
                    )
                    self.stack = self.stack[:1]
                except InterruptedError:
                    continue
                except (OSError, ValueError, KeyError) as error:
                    log = task_directory(self.root) / "diagnostics.log"
                    log.write_text(traceback.format_exc(), encoding="utf-8")
                    self.last_exit = 1
                    self.output.line(str(error), "red")
                    self.output.line(f"Diagnostics: {log.relative_to(self.root)}")
                    self.stack = self.stack[:1]
        except (KeyboardInterrupt, EOFError):
            self.output.line("Launcher closed.")
            return 0
