"""Opt-in process-lifetime workaround for an unloaded Windows NVIDIA driver DLL."""

import json
import os
import sys
from pathlib import Path


def _pin_windows(path):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleFileNameW.argtypes = [
        wintypes.HMODULE,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    kernel.GetModuleFileNameW.restype = wintypes.DWORD
    kernel.GetModuleHandleExW.argtypes = [
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.HMODULE),
    ]
    kernel.GetModuleHandleExW.restype = wintypes.BOOL
    # Search dependencies only beside this explicitly selected DLL and in System32.
    library = ctypes.WinDLL(str(path), winmode=0x100 | 0x800)
    name = ctypes.create_unicode_buffer(32768)
    length = kernel.GetModuleFileNameW(library._handle, name, len(name))
    if not length or length >= len(name):
        raise ctypes.WinError(ctypes.get_last_error())
    actual = Path(name.value).resolve()
    if actual != path:
        raise RuntimeError(f"Requested driver {path}, but Windows loaded {actual}")
    handle = wintypes.HMODULE()
    # PIN | FROM_ADDRESS. No loader-notification callback is installed.
    if not kernel.GetModuleHandleExW(0x1 | 0x4, library._handle, ctypes.byref(handle)):
        raise ctypes.WinError(ctypes.get_last_error())
    if handle.value is None:
        raise RuntimeError("Windows returned a null pinned module handle")
    return {"path": str(actual), "base": hex(handle.value), "pinned": True}


def pin_from_environment():
    value = os.environ.get("DECODERLAB_TEST_PIN_NVIDIA_DLL")
    if not value:
        return None
    if sys.platform != "win32":
        raise RuntimeError("The NVIDIA DLL pin workaround is Windows-only")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("The NVIDIA DLL pin path must be absolute")
    path = path.resolve()
    store = Path(os.environ["SystemRoot"]) / "System32/DriverStore/FileRepository"
    if path.name.lower() != "nvdxgdmal64.dll" or not path.is_relative_to(
        store.resolve()
    ):
        raise ValueError(
            "Select installed nvdxgdmal64.dll from the Windows DriverStore"
        )
    if not path.is_file():
        raise FileNotFoundError(path)
    result = {
        **_pin_windows(path),
        "pid": os.getpid(),
        "torch_loaded": "torch" in sys.modules,
    }
    log = os.environ.get("DECODERLAB_TEST_PIN_LOG_DIR")
    if log:
        output = Path(log)
        output.mkdir(parents=True, exist_ok=True)
        with (output / f"pin-{os.getpid()}.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(result) + "\n")
    return result
