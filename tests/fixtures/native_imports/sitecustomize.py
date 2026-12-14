"""Load optional PyArrow before application imports in test subprocesses."""

if __package__:
    from .windows_driver import pin_from_environment
else:
    from windows_driver import pin_from_environment

try:
    pin_from_environment()
except Exception:  # noqa: BLE001 - A failed opt-in pin must stop startup.
    # Python otherwise prints sitecustomize errors and continues startup.
    import os
    import traceback

    traceback.print_exc()
    os._exit(86)

try:
    import pyarrow  # noqa: F401
except ModuleNotFoundError as error:
    if error.name != "pyarrow":
        raise


def subprocess_launcher(original, *, cpu_only):
    import os
    from pathlib import Path

    startup = str(Path(__file__).parent)

    def environment(kwargs):
        env = dict(os.environ if kwargs.get("env") is None else kwargs["env"])
        paths = env.get("PYTHONPATH", "").split(os.pathsep)
        env["PYTHONPATH"] = os.pathsep.join(
            [startup, *(p for p in paths if p and p != startup)]
        )
        env["DECODERLAB_TEST_CPU_ONLY"] = "1" if cpu_only else "0"
        if cpu_only:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        kwargs["env"] = env

    # asyncio subclasses Popen on Windows, so preserve its class interface.
    if isinstance(original, type):

        class OrderedPopen(original):
            def __init__(self, *args, **kwargs):
                environment(kwargs)
                super().__init__(*args, **kwargs)

        return OrderedPopen

    def launch(*args, **kwargs):
        environment(kwargs)
        return original(*args, **kwargs)

    return launch


def _initialize_children():
    import os
    import subprocess

    mode = os.environ.get("DECODERLAB_TEST_CPU_ONLY")
    if mode in {"0", "1"}:
        if mode == "1":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        subprocess.Popen = subprocess_launcher(subprocess.Popen, cpu_only=mode == "1")


_initialize_children()
