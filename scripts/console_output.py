"""Small optional-Rich presentation layer; raw diagnostics remain in files."""

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


class Console:
    def __init__(self, *, stream=None, rich=True):
        self.stream = sys.stderr if stream is None else stream
        self.rich = None
        if rich and self.stream.isatty() and "NO_COLOR" not in os.environ:
            try:
                RichConsole = import_module("rich.console").Console
            except ImportError:
                pass
            else:
                self.rich = RichConsole(file=self.stream, highlight=False, markup=False)

    def line(self, level, message):
        text = f"{level:<5} {message}"
        if self.rich is not None:
            style = {
                "PASS": "green",
                "FAIL": "red",
                "WARN": "yellow",
                "RUN": "cyan",
            }.get(level, "")
            self.rich.print(text, style=style, soft_wrap=True)
        else:
            print(text, file=self.stream, flush=True)

    def activity(self, label, *, tests=None, announce=True):
        return Activity(self, label, tests, announce)

    def artifact(self, label, path, root):
        path = Path(path).resolve()
        try:
            value = path.relative_to(root.resolve()).as_posix()
        except ValueError:
            value = str(path)
        self.line("INFO", f"{label}: {value}")


class Activity:
    def __init__(self, console, label, tests, announce=True):
        self.console, self.label, self.tests = console, label, tests
        self.announce = announce
        self.started = self.active = time.monotonic()
        self.last_display = self.started
        self.lines: int | None = 0
        self.total = None
        self.completed = set()
        self.current = ""
        self.offset = 0
        self.live = None
        self.warnings = set()
        self.extra_warning_lines = 0
        self.progress = ""
        self.native_inventory = ""
        self.mutation = label.lower().startswith("mutation")
        if self.mutation:
            self.lines = None
            self.progress = "waiting for campaign phase"

    def __enter__(self):
        if self.announce:
            self.console.line("RUN", self.label)
        if self.console.rich is not None:
            Live = import_module("rich.live").Live

            self.live = Live(
                "", console=self.console.rich, auto_refresh=False, transient=True
            )
            self.live.start()
        return self

    def output(self, line=""):
        if self.lines is not None:
            self.lines += 1
        self.active = time.monotonic()
        clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip()
        if clean.startswith("Native inventory (all generated mutants) |"):
            self.native_inventory = clean
        if self.mutation:
            # Pinned mutmut 3.10 native display. Decode presentation only;
            # outcomes/cache and the complete original log stay untouched.
            native = re.search(r"(\d+)/(\d+)\s+🎉", clean)
            if native:
                counts = {"not checked": int(native[2]) - int(native[1])}
                for symbol, name in (
                    ("🎉", "detected"),
                    ("🫥", "no tests"),
                    ("⏰", "timeout"),
                    ("🤔", "suspicious"),
                    ("🙁", "survived"),
                    ("🔇", "skipped"),
                    ("🧙", "caught by type check"),
                ):
                    match = re.search(re.escape(symbol) + r"\s*(\d+)", clean)
                    if match:
                        counts[name] = int(match[1])
                line = json.dumps(counts)
            elif percent := re.search(r"\[\s*\d+%\]", clean):
                self.progress = "baseline tests | " + percent[0]
            elif "Uninstrumented compiler preflight:" in clean:
                self.progress = "compiler preflight"
            else:
                for phase in (
                    "Creating Linux environment",
                    "Environment reused:",
                    "Environment ready:",
                    "Running stats",
                    "Running clean tests",
                    "Running forced fail test",
                    "Generating mutants",
                    "CPU inventory:",
                ):
                    if phase in clean:
                        self.progress = phase.rstrip(":")
        try:
            counts = json.loads(line)
        except (ValueError, TypeError):
            counts = None
        if isinstance(counts, dict) and "not checked" in counts:
            self.progress = str(
                {
                    name: value
                    for name, value in counts.items()
                    if isinstance(value, int)
                }
            )
        elif line.startswith(
            (
                "Native batch ",
                "CPU phase",
                "GPU phase",
                "Controls |",
                "Targeted survivors |",
            )
        ):
            self.progress = line.strip()[:160]
        warning = re.search(
            r"(?:UserWarning|RuntimeWarning|FutureWarning|DeprecationWarning|WARNING):\s*(.+)",
            line,
        )
        if warning is None:
            warning = re.search(r"^W\d{4}\s.*?\]\s*(?:\[[^\]]+\]\s*)?(.+)", line)
        if warning:
            message = warning[1].strip()
            if message not in self.warnings:
                if len(self.warnings) < 3:
                    self.warnings.add(message)
                    self.console.line("WARN", message[:180])
                else:
                    self.extra_warning_lines += 1

    def _tests(self):
        if self.tests is None:
            return
        collection = self.tests / "collection.json"
        if self.total is None and collection.exists():
            try:
                self.total = len(json.loads(collection.read_text(encoding="utf-8")))
                self.active = time.monotonic()
            except json.JSONDecodeError:
                pass  # The worker may still be writing this small file.
        events = self.tests / "events.jsonl"
        if events.exists():
            with events.open(encoding="utf-8") as stream:
                stream.seek(self.offset)
                while True:
                    start = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        self.offset = start
                        break
                    event = json.loads(line)
                    self.current = event["nodeid"].rsplit("::", 1)[-1]
                    if event["when"] == "teardown":
                        self.completed.add(event["nodeid"])
                    self.active = time.monotonic()

    def tick(self, *, force=False):
        self._tests()
        now = time.monotonic()
        if not force and now - self.last_display < (1 if self.live else 10):
            return
        self.last_display = now
        progress = (
            f"{len(self.completed)}/{self.total} tests"
            if self.total
            else "awaiting test collection"
            if self.tests is not None and self.total is None
            else "no tests selected"
            if self.tests is not None
            else f"{self.lines} output lines"
            if self.lines is not None
            else "awaiting completion"
            if not self.mutation
            else "campaign active"
        )
        text = f"{self.label} | {progress} | elapsed {duration(now - self.started)} | quiet {duration(now - self.active)}"
        if self.progress:
            text += " | " + self.progress
        if self.native_inventory:
            text += " | " + self.native_inventory
        if self.total and len(self.completed) == self.total:
            text += " | finalizing phase"
        elif self.current:
            text += " | " + (
                self.current if len(self.current) <= 48 else self.current[:45] + "..."
            )
        if self.live is not None:
            self.live.update(text, refresh=True)
        else:
            self.console.line("LIVE", text)

    def __exit__(self, *args):
        if self.live is not None:
            self.live.stop()
        if self.extra_warning_lines:
            self.console.line(
                "WARN",
                f"Additional warning lines in full log: {self.extra_warning_lines}",
            )


def stream_command(
    command, env, log, *, cwd, activity=None, verbose=False, preserve_terminal=False
):
    """Drain both child streams fully, retaining quiet-period heartbeat updates."""
    process_options: dict = {
        "start_new_session": os.name != "nt" and not preserve_terminal
    }
    # Terminal-owning tools must stay in the foreground group as well as session.
    # A separate group can stop sudo when it manipulates the controlling terminal.
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env={**env, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **process_options,
    )
    pending = queue.Queue(maxsize=256)

    def read():
        try:
            assert process.stdout is not None
            for line in process.stdout:
                pending.put(line)
        except Exception as error:  # noqa: BLE001 - Propagate reader errors to the caller.
            pending.put(error)
        finally:
            pending.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()

    def stop_child():
        if os.name != "nt" and preserve_terminal:
            # Never signal our shared foreground process group. sudo forwards
            # termination to its command; terminal Ctrl+C also reaches the job.
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        else:
            from scripts.mutation.mutation_testing import stop

            stop(process)

    try:
        with log.open("w", encoding="utf-8") as stream:
            while True:
                try:
                    line = pending.get(timeout=0.5)
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if isinstance(line, Exception):
                    raise line
                if line:
                    stream.write(line)
                    stream.flush()
                    if activity:
                        activity.output(line)
                    if verbose or activity is None:
                        try:
                            print(line, end="", flush=True)
                        except UnicodeEncodeError:
                            encoding = sys.stdout.encoding or "utf-8"
                            print(
                                line.encode(encoding, errors="backslashreplace").decode(
                                    encoding
                                ),
                                end="",
                                flush=True,
                            )
                if activity:
                    activity.tick()
        if activity is not None:
            while process.poll() is None:
                activity.tick()
                try:
                    return process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        return process.wait()
    except KeyboardInterrupt:
        if len(command) > 1 and Path(command[1]).as_posix().endswith(
            "scripts/mutation/wsl.py"
        ):
            # The bridge must finish Linux child cleanup and export before Windows
            # tears down wsl.exe. Keep draining its pipe during the grace period.
            if os.name != "nt":
                import signal

                try:
                    os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 60
            with log.open("a", encoding="utf-8") as stream:
                while process.poll() is None and time.monotonic() < deadline:
                    try:
                        tail = pending.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    except KeyboardInterrupt:
                        continue
                    if isinstance(tail, str):
                        stream.write(tail)
                        stream.flush()
                        if activity:
                            activity.output(tail)
            if process.poll() is not None:
                process.wait()
                return 130
        stop_child()
        return 130
    finally:
        if process.poll() is None:
            stop_child()
        # A cancelled consumer must not leave the reader blocked on a full queue.
        with log.open("a", encoding="utf-8") as stream:
            while reader.is_alive() or not pending.empty():
                try:
                    tail = pending.get(timeout=0.1)
                except queue.Empty:
                    continue
                if isinstance(tail, str):
                    stream.write(tail)
        reader.join()
        if process.stdout is not None:
            process.stdout.close()


def record_exception():
    path = os.environ.get("DECODERLAB_TASK_DIAGNOSTICS")
    if path:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(traceback.format_exc())


def task_directory(root):
    path = root / "test-results/tasks" / uuid.uuid4().hex[:12]
    path.mkdir(parents=True)
    return path


def cli(main, root, label):
    """Keep legacy exceptions untouched; human mode gets a concise failure + log."""
    if "--human" not in sys.argv:
        return main()
    try:
        return main()
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - CLI diagnostic boundary.
        directory = task_directory(root)
        log = directory / "diagnostics.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        console = Console()
        console.line(
            "FAIL" if not isinstance(error, KeyboardInterrupt) else "WARN",
            f"{label}: {error or 'interrupted'}",
        )
        console.artifact("Diagnostics", log, root)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


@contextmanager
def captured(console, label, log, *, announce=True):
    with (
        console.activity(label, announce=announce) as activity,
        log.open("a", encoding="utf-8") as stream,
    ):
        activity.lines = None
        stopped = threading.Event()

        def heartbeat():
            while not stopped.wait(1):
                activity.tick()

        ticker = threading.Thread(target=heartbeat, daemon=True)
        ticker.start()
        try:
            with redirect_stdout(stream), redirect_stderr(stream):
                yield
        finally:
            stopped.set()
            ticker.join()


def human_script(script, arguments, root, label):
    """Present a small script without changing its normal stdout/JSON protocol."""
    from scripts.testing.windows_compatibility import native_fault

    console = Console()
    console.line(
        "INFO",
        f"Environment: {Path(sys.prefix).name} | Python {sys.version.split()[0]}",
    )
    directory = task_directory(root)
    log, diagnostics = directory / "output.log", directory / "diagnostics.log"
    log.touch()
    console.artifact("Live log", log, root)
    arguments = [arg for arg in arguments if arg != "--human"]
    command = [sys.executable, str(script), *arguments]
    (directory / "command.json").write_text(
        json.dumps({"command": command, "cwd": str(root)}, indent=2), encoding="utf-8"
    )
    started = time.monotonic()
    with console.activity(label) as activity:
        code = stream_command(
            command,
            {**os.environ, "DECODERLAB_TASK_DIAGNOSTICS": str(diagnostics)},
            log,
            cwd=root,
            activity=activity,
        )
    text = log.read_text(encoding="utf-8")
    process_code = code
    diagnostic = native_fault(code, text, "cpu" if "cpu" in arguments else "other")
    if diagnostic:
        code = code or 1
    level = "PASS" if code == 0 else "WARN" if code == 130 else "FAIL"
    if code:
        reason = next(
            (
                line
                for line in text.splitlines()
                if line.startswith(("FAIL (", "Windows compatibility:"))
            ),
            "",
        )
        if reason:
            console.line("INFO", reason)
        if diagnostic:
            console.line("WARN", diagnostic["message"])
        console.artifact("Log", log, root)
        if diagnostics.exists():
            console.artifact("Diagnostics", diagnostics, root)
    elif "windows_compatibility" in script.stem:
        try:
            value, _ = json.JSONDecoder().raw_decode(text.lstrip())
            console.line(
                "INFO", f"Workaround: {'enabled' if value['enabled'] else 'disabled'}"
            )
            if value.get("driver_version"):
                console.line("INFO", "Driver: " + value["driver_version"])
            if value.get("environment_override"):
                console.line(
                    "WARN",
                    "An explicit environment override is set; unset it in the parent terminal to clear it.",
                )
            if Path(value["settings"]).exists():
                console.artifact("Local setting", Path(value["settings"]), root)
            else:
                console.line("INFO", "No saved compatibility setting")
        except (ValueError, KeyError):
            console.artifact("Details", log, root)
    else:
        for line in text.splitlines():
            if line.startswith(("PyTorch:", "CUDA build:", "GPU:")):
                console.line("INFO", line)
    if not code and activity.warnings:
        console.artifact("Warnings log", log, root)
    console.line(
        level,
        f"{label} | {'completed' if code == 0 else 'interrupted' if code == 130 else 'failed'} | {duration(time.monotonic() - started)}",
    )
    (directory / "result.json").write_text(
        json.dumps(
            {
                "exit_code": code,
                "process_exit_code": process_code,
                "status": level,
                "seconds": time.monotonic() - started,
            }
        ),
        encoding="utf-8",
    )
    return code


def human_command(command, root, label):
    """Present a noninteractive developer command; its native output stays intact in a log."""
    from scripts.testing.windows_compatibility import native_fault

    console = Console()
    directory = task_directory(root)
    log = directory / "output.log"
    log.touch()
    console.artifact("Live log", log, root)
    (directory / "command.json").write_text(
        json.dumps({"command": command, "cwd": str(root)}, indent=2), encoding="utf-8"
    )
    started = time.monotonic()
    with console.activity(label) as activity:
        raw_code = stream_command(
            command, dict(os.environ), log, cwd=root, activity=activity
        )
    text = log.read_text(encoding="utf-8")
    fault = native_fault(raw_code, text, "other")
    code = raw_code or (1 if fault else 0)
    if fault:
        console.line("WARN", fault["message"])
        console.line(
            "INFO", f"Process exit: {raw_code} (0x{raw_code & 0xFFFFFFFF:08X})"
        )
    # Surface useful results, not backend build chatter or raw dictionaries.
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and "campaigns" in payload:
        console.line(
            "INFO",
            "Selected: "
            + (Path(payload["selected"]).name if payload.get("selected") else "none"),
        )
        for campaign in payload["campaigns"]:
            console.line(
                "INFO", f"{campaign['name']} | {campaign['kind']} | {campaign['state']}"
            )
        if not payload["campaigns"]:
            console.line("INFO", "No campaigns")
    elif isinstance(payload, dict) and "cleanup" in payload:
        if payload["cleanup"] == "preview":
            console.line(
                "INFO",
                f"Cleanup preview | {len(payload['candidates'])} unused environments | {payload['reclaimable_bytes'] / 1024**3:.2f} GiB estimated",
            )
            for row in payload["candidates"]:
                console.line(
                    "INFO", f"{row['name']} | {row['size_bytes'] / 1024**3:.2f} GiB"
                )
            console.line(
                "INFO",
                "Review these candidates, then confirm with token: " + payload["token"],
            )
        else:
            console.line(
                "INFO",
                f"Cleanup | removed {len(payload['removed'])} | protected/changed {len(payload['skipped'])}",
            )
        for blocker in payload.get("blockers", []):
            console.line("WARN", blocker)
    elif (
        isinstance(payload, dict)
        and "environment" in payload
        and "workspace" in payload
    ):
        value = payload["environment"]
        console.line(
            "INFO",
            "Linux environment: "
            + ("selected | " + value["profile"] if value else "not set up"),
        )
        for row in payload.get("environments", []):
            references = (
                ", ".join(
                    f"{ref['campaign']} ({ref['state']})" for ref in row["campaigns"]
                )
                or "none"
            )
            console.line(
                "INFO",
                f"{row['name']} | {row['profile']} | Python {row['python_version']} | {row['size_bytes'] / 1024**3:.2f} GiB | campaigns: {references}"
                + (" | selected" if row["selected"] else ""),
            )
        for blocker in payload.get("blockers", []):
            console.line("WARN", blocker)
        console.line("INFO", "Linux workspace: " + payload["workspace"])
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        useful = [
            line
            for line in lines
            if line.startswith(
                (
                    "Task interpreter:",
                    "CPU test interpreter:",
                    "Created and selected campaign:",
                    "Selected campaign:",
                    "Selected revalidation child:",
                    "Report:",
                    "Verified bundle:",
                    "Environment ready:",
                    "Environment reused:",
                    "Linux workspace:",
                    "All checks passed",
                    "Success:",
                    "Mutation workflow:",
                )
            )
            or line.endswith((".whl", ".tar.gz", ".zip"))
        ]
        if code and not useful and not fault:
            useful = [
                line
                for line in lines
                if not line.startswith(("Traceback", "File ", "^"))
            ][-4:]
        for line in useful[:8]:
            console.line("INFO", line[:240])
    console.line(
        "PASS" if code == 0 else "WARN" if code == 130 else "FAIL",
        f"{label} | {'completed' if code == 0 else 'interrupted' if code == 130 else 'failed'} | {duration(time.monotonic() - started)}",
    )
    console.artifact("Full log", log, root)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "exit_code": code,
                "process_exit_code": raw_code,
                "seconds": time.monotonic() - started,
            }
        ),
        encoding="utf-8",
    )
    return code
