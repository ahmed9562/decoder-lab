from pathlib import Path

import pytest


def _configure_windows_compatibility():
    import os
    import sys

    from scripts.testing.windows_compatibility import apply_environment
    from tests.fixtures.native_imports.windows_driver import pin_from_environment

    gpu = "--run-gpu" in sys.argv or os.environ.get("DECODERLAB_TEST_CPU_ONLY") == "0"
    apply_environment(
        Path(__file__).resolve().parents[1], os.environ, "gpu" if gpu else "cpu"
    )
    pin_from_environment()


_configure_windows_compatibility()

import torch  # noqa: E402

from tests.categories import category_for  # noqa: E402
from tests.fixtures.prepared_data import prepared as prepared  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def native_subprocess_import_order(request):
    """Apply native import ordering even when a test supplies its own child env."""
    import subprocess

    from tests.fixtures.native_imports.sitecustomize import subprocess_launcher

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            subprocess,
            "Popen",
            subprocess_launcher(
                subprocess.Popen, cpu_only=not request.config.getoption("--run-gpu")
            ),
        )
        yield


def pytest_addoption(parser):
    parser.addoption(
        "--run-gpu",
        action="store_true",
        default=False,
        help="Run opt-in tests that execute real CUDA workloads.",
    )


def pytest_sessionstart(session):
    session.config.addinivalue_line("markers", "gpu: opt-in real CUDA verification")
    if session.config.getoption("--run-gpu") and not torch.cuda.is_available():
        raise pytest.UsageError(
            "--run-gpu requires a CUDA-enabled PyTorch build and GPU"
        )
    # Tiny CPU tests are slower and noisier with a large thread pool.
    torch.set_num_threads(1)


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.get_closest_marker("gpu") and not config.getoption("--run-gpu"):
            item.add_marker(
                pytest.mark.skip(reason="Real CUDA test; opt in with --run-gpu")
            )
        category = category_for(
            Path(str(item.path))
            .relative_to(Path(__file__).parent)
            .with_suffix("")
            .as_posix()
        )
        item.add_marker(getattr(pytest.mark, category))
