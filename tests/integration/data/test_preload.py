"""RAM preloading preserves token data and sampling semantics."""

from typing import Any, cast

import numpy as np
import pytest
import torch

from decoderlab.config import TrainConfig
from decoderlab.data.datasets import TextDataset, load_token_shards
from decoderlab.data.sampling import EpochDataset


@pytest.mark.parametrize("failure", ["memory", "truncated"])
def test_preload_reports_allocation_or_concurrent_shard_change(
    tmp_path, monkeypatch, failure
):
    np.arange(16, dtype="uint16").tofile(tmp_path / "tokens.bin")

    def read(*args, **kwargs):
        # Bound allocation to the validated length even if the file later grows.
        assert kwargs["count"] == 16
        if failure == "memory":
            raise MemoryError("allocation refused")
        return np.arange(15, dtype="uint16")

    monkeypatch.setattr(np, "fromfile", read)
    error, match = (
        (MemoryError, "Insufficient RAM")
        if failure == "memory"
        else (ValueError, "changed while loading")
    )
    with pytest.raises(error, match=match):
        load_token_shards(tmp_path, preload=True)


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("dtype", ["uint16", "uint32"])
@pytest.mark.parametrize("strategy", ["epoch", "random"])
def test_preloaded_and_mapped_batches_match(
    tmp_path, dtype, strategy, workers, monkeypatch
):
    from decoderlab.data import datasets

    executor = datasets.ThreadPoolExecutor
    launches = []

    def launch(*args, **kwargs):
        launches.append(kwargs["max_workers"])
        return executor(*args, **kwargs)

    monkeypatch.setattr(datasets, "ThreadPoolExecutor", launch)
    for i in range(2):
        np.arange(i * 41, (i + 1) * 41, dtype=dtype).tofile(tmp_path / f"{i}.bin")
    mapped = load_token_shards(tmp_path, dtype=dtype)
    assert launches == []
    ram = load_token_shards(
        tmp_path, dtype=dtype, preload=True, preload_workers=workers
    )
    assert launches == ([] if workers == 1 else [2])
    for left, right in zip(mapped, ram, strict=True):
        assert isinstance(left, np.memmap)
        assert not left.flags.writeable
        assert type(right) is np.ndarray
        assert right.dtype == np.dtype(dtype)
        assert not right.flags.writeable
        np.testing.assert_array_equal(left, right)
    make = (
        (lambda shards: EpochDataset(shards, 8, shuffle=True, seed=42))
        if strategy == "epoch"
        else (lambda shards: TextDataset(shards, 8))
    )
    left, right = make(mapped), make(ram)
    for _ in range(6):
        state = torch.get_rng_state()
        a = left.get_batch_on_cpu(3)
        torch.set_rng_state(state)
        b = right.get_batch_on_cpu(3)
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_preload_must_be_boolean(tmp_path):
    with pytest.raises(TypeError, match="preload"):
        TrainConfig(preload=cast(Any, "true"))
    with pytest.raises(TypeError, match="preload"):
        load_token_shards(tmp_path, preload=cast(Any, "true"))


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_preload_workers(tmp_path, workers):
    with pytest.raises(ValueError, match="preload_workers"):
        load_token_shards(tmp_path, preload_workers=workers)
    with pytest.raises(ValueError, match="preload_workers"):
        TrainConfig(preload_workers=workers)


def test_concurrent_preload_propagates_read_failure(tmp_path, monkeypatch):
    for i in range(3):
        np.arange(16, dtype="uint16").tofile(tmp_path / f"{i}.bin")

    def fail(*args, **kwargs):
        raise OSError("read failed")

    monkeypatch.setattr(np, "fromfile", fail)
    with pytest.raises(OSError, match="read failed"):
        load_token_shards(tmp_path, preload=True, preload_workers=2)
