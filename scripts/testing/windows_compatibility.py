"""Local, opt-in Windows CPU test compatibility settings and fault diagnostics."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.console_output import cli, human_script, record_exception  # noqa: E402

SETTING = ".vscode/test-compatibility.json"
PIN = "DECODERLAB_TEST_PIN_NVIDIA_DLL"


def _display_drivers():
    import winreg

    key = (
        r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    )
    rows = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as parent:
        for index in range(winreg.QueryInfoKey(parent)[0]):
            name = winreg.EnumKey(parent, index)
            try:
                with winreg.OpenKey(parent, name) as child:
                    provider = winreg.QueryValueEx(child, "ProviderName")[0]
                    if "nvidia" not in provider.lower():
                        continue
                    rows.append(
                        {
                            "files": winreg.QueryValueEx(
                                child, "InstalledDisplayDrivers"
                            )[0],
                            "version": winreg.QueryValueEx(child, "DriverVersion")[0],
                        }
                    )
            except OSError as error:
                if error.winerror not in {2, 5}:
                    raise
    return rows


def validate_path(value):
    path = Path(value)
    store = Path(os.environ["SystemRoot"]) / "System32/DriverStore/FileRepository"
    if not path.is_absolute():
        raise ValueError("The installed driver path must be absolute")
    path = path.resolve()
    if path.name.lower() != "nvdxgdmal64.dll" or not path.is_relative_to(
        store.resolve()
    ):
        raise ValueError("Expected installed nvdxgdmal64.dll in Windows DriverStore")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def discover_driver():
    if sys.platform != "win32":
        raise ValueError("The NVIDIA CPU test workaround is Windows-only")
    candidates = {}
    for row in _display_drivers():
        files = row["files"]
        for entry in [files] if isinstance(files, str) else files:
            for value in entry.split(","):
                if not value.strip():
                    continue
                path = (
                    Path(os.path.expandvars(value.strip())).parent / "nvdxgdmal64.dll"
                )
                if path.is_file():
                    path = validate_path(str(path))
                    candidates[str(path)] = {
                        "dll_path": str(path),
                        "driver_version": row["version"],
                    }
    if len(candidates) != 1:
        raise ValueError(
            "Cannot identify one active NVIDIA driver DLL; no setting changed"
        )
    return next(iter(candidates.values()))


def read_settings(root):
    path = root / SETTING
    value = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"enabled": False}
    )
    if not isinstance(value, dict) or type(value.get("enabled")) is not bool:
        raise ValueError("Invalid local Windows compatibility settings")
    return value


def write_settings(root, value):
    path = root / SETTING
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix="compatibility-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def apply_environment(root, env, compute):
    """Set a pin only in CPU workers; preserve explicit CPU path overrides."""
    if compute != "cpu":
        env.pop(PIN, None)
        return
    if env.get(PIN):
        return
    if sys.platform != "win32":
        return
    setting = read_settings(root)
    if not setting["enabled"]:
        return
    active = discover_driver()
    if active["dll_path"] != setting.get("dll_path") or active[
        "driver_version"
    ] != setting.get("driver_version"):
        raise ValueError(
            "Saved NVIDIA driver changed; use Tests > Windows compatibility > Enable again"
        )
    env[PIN] = active["dll_path"]


def native_fault(code, log, compute):
    access_violation = code & 0xFFFFFFFF == 0xC0000005
    access_violation |= "windows fatal exception: access violation" in log.lower()
    if not access_violation:
        return None
    message = (
        "Native fault detected: Windows access violation. Passed assertions do not "
        "establish clean native execution. This alone does not confirm an NVIDIA cause."
    )
    if compute == "cpu":
        message += (
            " For the observed unloaded-NVIDIA-driver issue, use Tests > Windows "
            "compatibility > Enable, then start a fresh CPU run. Status and Disable "
            "are in the same menu. Original logs/results are preserved; no automatic retry."
        )
    return {"kind": "access violation", "message": message}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("enable", "status", "disable"))
    parser.add_argument(
        "--human",
        action="store_true",
        help="Compact output with complete diagnostic logs",
    )
    args = parser.parse_args(argv)
    if args.human:
        return human_script(
            Path(__file__),
            list(sys.argv[1:] if argv is None else argv),
            ROOT,
            f"Windows compatibility | {args.operation}",
        )
    try:
        if args.operation == "enable":
            value = {"enabled": True, **discover_driver()}
            write_settings(ROOT, value)
        elif args.operation == "disable":
            value = {"enabled": False}
            write_settings(ROOT, value)
        else:
            value = read_settings(ROOT)
            if value["enabled"] and sys.platform == "win32":
                env = {}
                apply_environment(ROOT, env, "cpu")
        print(
            json.dumps(
                {
                    "settings": str(ROOT / SETTING),
                    **value,
                    "environment_override": os.environ.get(PIN),
                    "applies_on_this_platform": sys.platform == "win32",
                },
                indent=2,
            )
        )
        print("Applies to subsequent CPU test processes only; no automatic rerun.")
        if os.environ.get(PIN):
            print(
                f"Explicit {PIN} overrides the local setting; unset it in the launching terminal to clear it."
            )
        return 0
    except (OSError, ValueError, KeyError) as error:
        record_exception()
        print(f"Windows compatibility: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli(main, ROOT, "Windows compatibility"))
