"""Terminal progress, plain fallback and complete diagnostic preservation."""

import io
import json
import os
import sys

import pytest

from scripts import console_output as output


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_privileged_stream_preserves_foreground_terminal_group(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.setattr(output, "os", SimpleNamespace(name="posix"))
    child = SimpleNamespace(
        stdout=io.StringIO("apt details\n"), wait=lambda: 0, poll=lambda: 0
    )
    launch = Mock(return_value=child)
    monkeypatch.setattr(output.subprocess, "Popen", launch)
    assert (
        output.stream_command(
            ["apt"], {}, tmp_path / "apt.log", cwd=tmp_path, preserve_terminal=True
        )
        == 0
    )
    options = launch.call_args.kwargs
    assert options["start_new_session"] is False
    assert "process_group" not in options and "preexec_fn" not in options
    assert (tmp_path / "apt.log").read_text() == "apt details\n"


@pytest.mark.skipif(
    sys.platform != "linux", reason="POSIX terminal job control requires Linux/WSL"
)
def test_privileged_stream_can_control_its_foreground_terminal(tmp_path):
    from tests.fixtures.posix_terminal import probe

    result = probe(output.Path(__file__).resolve().parents[2], tmp_path)
    assert result["exit_code"] == 0, result
    assert "TTY_READY" in result["output"]


def test_terminal_stream_interruption_never_signals_shared_foreground_group(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from scripts.mutation import mutation_testing

    alive = [True]
    child = SimpleNamespace(
        stdout=io.StringIO("apt details\n"),
        poll=lambda: None if alive[0] else 0,
        wait=Mock(return_value=0),
        kill=Mock(),
        terminate=Mock(side_effect=lambda: alive.__setitem__(0, False)),
    )
    monkeypatch.setattr(output, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(output.subprocess, "Popen", Mock(return_value=child))
    group_stop = Mock(side_effect=AssertionError("Must not signal the shared group"))
    monkeypatch.setattr(mutation_testing, "stop", group_stop)

    def interrupt(line):
        raise KeyboardInterrupt()

    assert (
        output.stream_command(
            ["apt"],
            {},
            tmp_path / "apt.log",
            cwd=tmp_path,
            preserve_terminal=True,
            activity=SimpleNamespace(output=interrupt),
        )
        == 130
    )
    group_stop.assert_not_called()
    child.terminate.assert_called_once()
    assert (tmp_path / "apt.log").read_text() == "apt details\n"


@pytest.mark.parametrize("frontend", ["generic", "script"])
def test_live_log_exists_and_is_announced_before_child_starts(
    tmp_path, monkeypatch, capsys, frontend
):
    def run(command, env, log, **kwargs):
        assert log.is_file()
        before = capsys.readouterr().err
        assert "Live log:" in before
        assert log.relative_to(tmp_path).as_posix() in before
        log.write_text("PyTorch: probe\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(output, "stream_command", run)
    if frontend == "generic":
        assert (
            output.human_command([sys.executable, "unused.py"], tmp_path, "Build") == 0
        )
    else:
        assert output.human_script(tmp_path / "unused.py", [], tmp_path, "Probe") == 0


@pytest.mark.parametrize("code", [0, 7, 130])
def test_generic_task_retains_full_output_and_exit_code(tmp_path, capsys, code):
    script = tmp_path / "probe.py"
    script.write_text(
        "import sys\nprint('backend chatter')\nprint('result detail', file=sys.stderr)\nsys.exit(int(sys.argv[1]))\n"
    )
    command = [sys.executable, str(script), str(code)]
    assert output.human_command(command, tmp_path, "Quality") == code
    visible = capsys.readouterr().err
    if not code:
        assert "backend chatter" not in visible
    assert ("PASS " if code == 0 else "WARN " if code == 130 else "FAIL ") in visible
    directory = next((tmp_path / "test-results/tasks").iterdir())
    assert "backend chatter" in (directory / "output.log").read_text()
    assert "result detail" in (directory / "output.log").read_text()
    assert json.loads((directory / "command.json").read_text())["command"] == command
    assert (
        json.loads((directory / "result.json").read_text())["process_exit_code"] == code
    )


def test_native_mutation_counters_are_progress_not_inferred_percentages():
    stream = io.StringIO()
    with output.Console(stream=stream, rich=False).activity("Mutation") as activity:
        activity.output('{"not checked": 12, "detected": 8, "survived": 2}\n')
        activity.tick(force=True)
    text = stream.getvalue()
    assert "'detected': 8" in text and "'not checked': 12" in text
    assert "%" not in text
    stream = io.StringIO()
    with output.Console(stream=stream, rich=False).activity("Mutation") as activity:
        activity.output('Controls | CPU | 16/16 checked | {"detected": 16}\n')
        activity.output(
            "Native inventory (all generated mutants) | 4000 total | 3984 not checked\n"
        )
        assert activity.progress.startswith("Controls | CPU | 16/16")
        activity.output(
            'Targeted survivors | CPU | 10/416 checked | {"survived": 10}\n'
        )
        activity.tick(force=True)
    assert "Targeted survivors | CPU | 10/416 checked" in stream.getvalue()
    assert "Native inventory (all generated mutants) | 4000 total" in stream.getvalue()


def test_native_emoji_summary_becomes_named_counts_and_baseline_has_own_progress():
    stream = io.StringIO()
    with output.Console(stream=stream, rich=False).activity(
        "Mutation | run"
    ) as activity:
        activity.output("............. [ 52%]\n")
        activity.tick(force=True)
        assert "baseline tests | [ 52%]" in stream.getvalue()
        activity.output(
            "\x1b[32m⠋ 80/100  🎉 60 🫥 3 ⏰ 2 🤔 1 🙁 10 🔇 4 🧙 0\x1b[0m\r"
        )
        activity.tick(force=True)
    text = stream.getvalue()
    assert "'not checked': 20" in text and "'detected': 60" in text
    assert "'survived': 10" in text and "'suspicious': 1" in text
    assert "output lines" not in text and "🎉" not in text


def test_campaign_status_has_readable_summary_without_raw_json(tmp_path, capsys):
    script = tmp_path / "status.py"
    value = {
        "selected": "/campaigns/example",
        "campaigns": [{"name": "example", "kind": "full", "state": "finished"}],
    }
    script.write_text("print(" + repr(json.dumps(value)) + ")")
    assert (
        output.human_command([sys.executable, str(script)], tmp_path, "Campaigns") == 0
    )
    text = capsys.readouterr().err
    assert "example | full | finished" in text and "Selected: example" in text
    assert '"campaigns"' not in text


@pytest.mark.parametrize("mode", ["status", "preview", "completed"])
def test_environment_management_has_readable_sizes_references_and_confirmation(
    tmp_path, capsys, mode
):
    row = {
        "name": "env-one",
        "profile": "cpu",
        "python_version": "3.12",
        "size_bytes": 1024**3,
        "campaigns": [{"campaign": "campaign-one", "state": "finished"}],
        "selected": False,
    }
    payload = {
        "workspace": "linux",
        "environment": {"profile": "cpu"},
        "environments": [row],
        "blockers": [],
    }
    if mode == "preview":
        payload.update(
            cleanup="preview",
            candidates=[row],
            reclaimable_bytes=1024**3,
            token="a" * 32,
        )
    elif mode == "completed":
        payload.update(cleanup="completed", removed=["unused"], skipped=["protected"])
    script = tmp_path / "environment_status.py"
    script.write_text("print(" + repr(json.dumps(payload)) + ")", encoding="utf-8")
    assert (
        output.human_command([sys.executable, str(script)], tmp_path, "Environment")
        == 0
    )
    visible = capsys.readouterr().err
    if mode == "status":
        assert "env-one" in visible and "campaign-one (finished)" in visible
    elif mode == "preview":
        assert "confirm with token: " + "a" * 32 in visible
    else:
        assert "removed 1 | protected/changed 1" in visible
    if mode != "completed":
        assert "1.00 GiB" in visible
    assert '"environments"' not in visible


@pytest.mark.parametrize("mode", ["plain", "missing", "no_color"])
def test_plain_output_is_structured_without_optional_rich(monkeypatch, mode):
    stream = Terminal()
    original = output.import_module

    def missing(name, *args, **kwargs):
        if name.startswith("rich"):
            raise ModuleNotFoundError("Optional Rich absent")
        return original(name, *args, **kwargs)

    monkeypatch.delenv("NO_COLOR", raising=False)
    if mode == "missing":
        monkeypatch.setattr(output, "import_module", missing)
    if mode == "no_color":
        monkeypatch.setenv("NO_COLOR", "1")
    console = output.Console(stream=stream, rich=mode != "plain")
    assert console.rich is None
    console.line("FAIL", "A real failure [literal brackets]")
    assert stream.getvalue() == "FAIL  A real failure [literal brackets]\n"
    assert "\x1b" not in stream.getvalue()


def test_rich_renderer_preserves_literal_messages_and_live_progress(monkeypatch):
    pytest.importorskip("rich")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    stream = Terminal()
    console = output.Console(stream=stream)
    assert console.rich is not None
    console.line("WARN", "[bold] is literal")
    with console.activity("CPU") as activity:
        activity.tick(force=True)
    Text = output.import_module("rich.text").Text

    plain = Text.from_ansi(stream.getvalue()).plain
    assert "[bold] is literal" in plain
    assert "elapsed" in plain and "quiet" in plain


def test_progress_tracks_finished_tests_partial_records_and_inactivity(
    tmp_path, monkeypatch
):
    now = [0.0]
    monkeypatch.setattr(output.time, "monotonic", lambda: now[0])
    stream = io.StringIO()
    console = output.Console(stream=stream, rich=False)
    (tmp_path / "collection.json").write_text(json.dumps(["first", "second"]))
    events = tmp_path / "events.jsonl"
    complete = json.dumps({"nodeid": "second", "when": "teardown"})
    events.write_text(
        json.dumps({"nodeid": "first", "when": "teardown"}) + "\n" + complete[:-2]
    )
    with console.activity("CPU", tests=tmp_path) as activity:
        activity.tick(force=True)
        assert "1/2 tests" in stream.getvalue()
        now[0] = 12.0
        activity.tick()
        assert "quiet 0:12" in stream.getvalue()
        with events.open("a") as writer:
            writer.write(complete[-2:] + "\n")
        activity.tick(force=True)
        assert "2/2 tests" in stream.getvalue()
        assert activity.completed == {"first", "second"}
    assert "%" not in stream.getvalue()


@pytest.mark.parametrize("verbose", [False, True])
def test_streaming_keeps_complete_output_and_exit_code(tmp_path, capsys, verbose):
    visible = io.StringIO()
    console = output.Console(stream=visible, rich=False)
    log = tmp_path / "child.log"
    with console.activity("CPU") as activity:
        code = output.stream_command(
            [
                sys.executable,
                "-c",
                "import sys;print('first');sys.stderr.write('UserWarning: important detail\\nfull diagnostic\\n');sys.exit(7)",
            ],
            os.environ.copy(),
            log,
            cwd=tmp_path,
            activity=activity,
            verbose=verbose,
        )
    assert code == 7
    assert "first" in log.read_text() and "full diagnostic" in log.read_text()
    assert ("full diagnostic" in capsys.readouterr().out) is verbose
    assert activity.lines == 3
    assert "WARN" in visible.getvalue() and "important detail" in visible.getvalue()


def test_warning_output_is_deduplicated_and_bounded():
    stream = io.StringIO()
    with output.Console(stream=stream, rich=False).activity("CPU") as activity:
        for line in (
            "W0000 00:00:00.0 1 kernel.py:1] [0/0] first",
            "UserWarning: first",
            "RuntimeWarning: second",
            "FutureWarning: third",
            "UserWarning: fourth",
        ):
            activity.output(line)
    visible = stream.getvalue()
    assert visible.count("first") == 1
    assert "fourth" not in visible
    assert activity.extra_warning_lines == 1 and "full log: 1" in visible
    assert "kernel.py" not in visible


@pytest.mark.parametrize("bridge", [False, True])
def test_interrupted_stream_preserves_queued_tail(tmp_path, monkeypatch, bridge):
    from types import SimpleNamespace

    from scripts.mutation import mutation_testing

    original = output.queue.Queue

    class InterruptedQueue(original):
        first = True

        def get(self, *args, **kwargs):
            if self.first:
                self.first = False
                raise KeyboardInterrupt
            return super().get(*args, **kwargs)

    process = SimpleNamespace(
        stdout=io.StringIO("first\ntail\n"), wait=lambda: 0, poll=lambda: 0
    )
    stopped = []
    monkeypatch.setattr(output.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(output.queue, "Queue", InterruptedQueue)
    monkeypatch.setattr(mutation_testing, "stop", lambda p: stopped.append(p))
    log = tmp_path / "interrupted.log"
    if bridge:
        monkeypatch.setattr(output.os, "killpg", lambda *a: None, raising=False)
        process.pid = 123
    command = ["python", "scripts/mutation/wsl.py"] if bridge else ["unused"]
    assert output.stream_command(command, {}, log, cwd=tmp_path) == 130
    assert stopped == ([] if bridge else [process])
    assert log.read_text() == "first\ntail\n"


def test_heartbeat_continues_after_child_closes_output(tmp_path, monkeypatch):
    from types import SimpleNamespace

    states = iter([None, None, 0])
    ticks = []

    def wait(timeout=None):
        if timeout is not None:
            raise output.subprocess.TimeoutExpired("task", timeout)
        return 0

    process = SimpleNamespace(
        stdout=io.StringIO(), wait=wait, poll=lambda: next(states, 0)
    )
    monkeypatch.setattr(output.subprocess, "Popen", lambda *a, **k: process)
    activity = SimpleNamespace(tick=lambda: ticks.append(True))
    assert (
        output.stream_command(
            ["unused"], {}, tmp_path / "quiet.log", cwd=tmp_path, activity=activity
        )
        == 0
    )
    assert len(ticks) == 2


def test_presentation_error_stops_child_and_keeps_raw_tail(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.mutation import mutation_testing

    alive = [True]
    process = SimpleNamespace(
        stdout=io.StringIO("head\ntail\n"), poll=lambda: None if alive[0] else 0
    )
    monkeypatch.setattr(output.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(mutation_testing, "stop", lambda p: alive.clear())

    def broken(line):
        raise RuntimeError("presentation failed")

    log = tmp_path / "presentation.log"
    with pytest.raises(RuntimeError, match="presentation failed"):
        output.stream_command(
            ["unused"], {}, log, cwd=tmp_path, activity=SimpleNamespace(output=broken)
        )
    assert not alive
    assert log.read_text() == "head\ntail\n"


@pytest.mark.parametrize(
    "error,code", [(RuntimeError("failure detail"), 1), (KeyboardInterrupt(), 130)]
)
def test_human_cli_errors_have_full_tracebacks_only_in_logs(
    tmp_path, monkeypatch, capsys, error, code
):
    monkeypatch.setattr(sys, "argv", ["tool", "--human"])

    def fail():
        raise error

    assert output.cli(fail, tmp_path, "Tests") == code
    console = capsys.readouterr()
    assert "Traceback" not in console.err
    log = next((tmp_path / "test-results/tasks").glob("*/diagnostics.log"))
    assert "Traceback" in log.read_text()
    assert type(error).__name__ in log.read_text()
    monkeypatch.setattr(sys, "argv", ["tool"])
    with pytest.raises(type(error)):
        output.cli(fail, tmp_path, "Tests")


@pytest.mark.parametrize(
    "case,expected", [("success", 0), ("failure", 1), ("native", 1)]
)
def test_human_script_hides_raw_noise_but_preserves_it(
    tmp_path, capsys, case, expected
):
    script = tmp_path / "task.py"
    if case == "failure":
        code = "raise RuntimeError('complete failure detail')"
    elif case == "native":
        code = "print('Windows fatal exception: access violation')"
    else:
        code = "print('PyTorch: test-version')"
    script.write_text(code)
    assert output.human_script(script, ["--human"], tmp_path, "Example") == expected
    visible = capsys.readouterr()
    assert "Traceback" not in visible.err
    directory = next((tmp_path / "test-results/tasks").iterdir())
    saved = json.loads((directory / "result.json").read_text())
    assert saved["exit_code"] == expected
    if case == "native":
        assert saved["process_exit_code"] == 0
        assert "PASS " not in visible.err
    if case == "failure":
        assert (
            "RuntimeError: complete failure detail"
            in (directory / "output.log").read_text()
        )
