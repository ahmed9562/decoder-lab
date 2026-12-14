"""Initialize optional native data libraries before PyTorch in test processes."""

from tests.fixtures.native_imports.windows_driver import pin_from_environment

pin_from_environment()

# Keep this ahead of conftest, fixtures and runner imports that load PyTorch.
# PyArrow is optional; a broken installed copy must still fail visibly.
try:
    import pyarrow  # noqa: F401
except ModuleNotFoundError as error:
    if error.name != "pyarrow":
        raise
