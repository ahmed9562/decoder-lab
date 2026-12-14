"""Shared assertions and scoped adapters for regression tests."""

from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


@contextmanager
def non_utf8_default_reads(monkeypatch, *paths):
    """Use CP1252 for default text reads of selected files, preserving real I/O.

    Explicit encodings and binary reads are untouched. This exercises the
    decoding consequence without changing the process or operating-system locale.
    """
    selected = {Path(path).resolve() for path in paths}
    original = Path.open
    original_read = Path.read_text

    def read_text(path, encoding=None, errors=None, **kwargs):
        # Intercept before pathlib normalizes None to UTF-8 in UTF-8 mode.
        if path.resolve() in selected and encoding in (None, "locale"):
            encoding = "cp1252"
        return original_read(path, encoding=encoding, errors=errors, **kwargs)

    def open_file(
        path, mode="r", buffering=-1, encoding=None, errors=None, newline=None
    ):
        if (
            path.resolve() in selected
            and "r" in mode
            and "b" not in mode
            and encoding in (None, "locale")
        ):
            encoding = "cp1252"
        return original(path, mode, buffering, encoding, errors, newline)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "open", open_file)
        scoped.setattr(Path, "read_text", read_text)
        yield


def required(value: T | None) -> T:
    assert value is not None, "Expected the configuration for this task"
    return value


def context_for_dashboard():
    from types import SimpleNamespace
    from typing import cast

    import numpy as np

    from decoderlab.data.sampling import EpochDataset
    from decoderlab.training.context import TrainingContext

    dataset = EpochDataset([np.arange(401)], 4, shuffle=False)
    dataset.get_batch_on_cpu(25)
    return cast(
        TrainingContext,
        SimpleNamespace(
            optimizer=SimpleNamespace(param_groups=[{"lr": 0.0001}]),
            train_ds=dataset,
            hellaswag=object(),
            step=5,
            tokens_seen=100,
        ),
    )
