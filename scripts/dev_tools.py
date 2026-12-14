"""Launch the optional interactive developer tools frontend from a checkout."""

import argparse
import os
import subprocess
import sys
import traceback
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    from scripts import task_runner

    interpreter = task_runner.load_task_python()
    if interpreter and os.path.normcase(str(interpreter.resolve())) != os.path.normcase(
        str(Path(sys.executable).resolve())
    ):
        return subprocess.run(
            [str(interpreter), str(Path(__file__).resolve())], cwd=ROOT, check=False
        ).returncode
    if any(find_spec(name) is None for name in ("InquirerPy", "rich")):
        print(
            'Developer menu requires the optional UI tools. Install: python -m pip install -e ".[dev,ui]"',
            file=sys.stderr,
        )
        return 2
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print(
            "Developer menu requires an interactive terminal. Use scripts/task_runner.py --list or direct CLI commands for automation.",
            file=sys.stderr,
        )
        return 2
    from scripts.ui.dev_tools import DeveloperTools

    try:
        return DeveloperTools().run()
    except (OSError, ValueError, KeyError) as error:
        from scripts.console_output import task_directory

        log = task_directory(ROOT) / "diagnostics.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"Launcher: {error}\nDiagnostics: {log}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
