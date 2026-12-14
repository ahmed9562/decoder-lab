"""Real foreground-terminal probe, using stdlib only and no privileged commands."""

import os
import subprocess
import sys
import time
from importlib import import_module


def probe(root, work, *, background=False):
    if sys.platform != "linux":
        raise RuntimeError("The terminal probe requires Linux/WSL")
    import select

    # POSIX-only APIs are loaded dynamically for Windows static analysis.
    pty = import_module("pty")
    killpg = import_module("os").killpg
    sigkill = import_module("signal").SIGKILL
    master, slave = pty.openpty()
    code = """import fcntl,os,sys,termios
from pathlib import Path
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
os.tcsetpgrp(0, os.getpgrp())
sys.path.insert(0, sys.argv[1])
from scripts import console_output as output
work = Path(sys.argv[2])
original = output.subprocess.Popen
def launch(*args, **kwargs):
    if sys.argv[3] == '1':
        kwargs['process_group'] = 0
    child = original(*args, **kwargs)
    (work / 'child.pid').write_text(str(child.pid))
    return child
output.subprocess.Popen = launch
child_code = "import os; os.tcsetpgrp(0, os.getpgrp()); print('TTY_READY', flush=True)"
code = output.stream_command([sys.executable, '-B', '-S', '-c', child_code], dict(os.environ), work / 'terminal.log', cwd=work, preserve_terminal=True)
print('CASE_EXIT', code, flush=True)
sys.exit(code)
"""
    child = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-S",
            "-c",
            code,
            str(root),
            str(work),
            str(int(background)),
        ],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        start_new_session=True,
    )
    os.close(slave)
    data = bytearray()
    deadline = time.monotonic() + 10
    try:
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.1)[0]:
                try:
                    block = os.read(master, 8192)
                except OSError:
                    break  # Linux PTY returns EIO after its slave closes.
                if not block:
                    break
                data.extend(block)
            if child.poll() is not None:
                break
        try:
            child.wait(timeout=max(0.01, deadline - time.monotonic()))
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
        state = None
        if timed_out:
            # Only terminate this probe's own processes, never the caller's tty job.
            recorded = work / "child.pid"
            if recorded.exists():
                from pathlib import Path

                status = Path("/proc") / recorded.read_text().strip() / "status"
                if status.exists():
                    state = next(
                        (
                            line
                            for line in status.read_text().splitlines()
                            if line.startswith("State:")
                        ),
                        None,
                    )
                try:
                    os.kill(int(recorded.read_text()), sigkill)
                except ProcessLookupError:
                    pass
            try:
                killpg(child.pid, sigkill)
            except ProcessLookupError:
                pass
        child.wait(timeout=5)
        return {
            "exit_code": child.returncode,
            "timed_out": timed_out,
            "child_state": state,
            "output": data.decode("utf-8", errors="replace"),
        }
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        os.close(master)
