"""Background preparation preserves consumption, RNG and resume semantics."""

import queue
import threading
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from decoderlab.data.datasets import TextDataset
from decoderlab.data.prefetch import BatchPrefetcher
from decoderlab.data.sampling import EpochDataset


@pytest.fixture(autouse=True)
def bounded_prefetch_waits(monkeypatch):
    """A broken producer must fail this test, not hang the entire test worker."""
    original_get = queue.Queue.get
    original_join = threading.Thread.join

    def get(self, block=True, timeout=None):
        if (
            threading.current_thread() is threading.main_thread()
            and block
            and timeout is None
        ):
            timeout = 5
        return original_get(self, block=block, timeout=timeout)

    def join(self, timeout=None):
        if self.name == "decoderlab-batch-prefetch" and timeout is None:
            original_join(self, timeout=5)
            assert not self.is_alive(), "Prefetch shutdown did not unblock its producer"
            return None
        return original_join(self, timeout=timeout)

    monkeypatch.setattr(queue.Queue, "get", get)
    monkeypatch.setattr(threading.Thread, "join", join)


def dataset(strategy, rank=0, world_size=1):
    shards = [np.arange(25), np.arange(25, 81)]
    if strategy == "random":
        ds = TextDataset(shards, 4, rank=rank, world_size=world_size)
        ds.batch_generator = torch.Generator().manual_seed(42)
        return ds
    return EpochDataset(
        shards,
        4,
        shuffle=strategy == "shuffle",
        seed=42,
        rank=rank,
        world_size=world_size,
    )


def same_state(left, right):
    if "rng_state" in left:
        assert torch.equal(left["rng_state"], right["rng_state"])
        left, right = dict(left), dict(right)
        del left["rng_state"], right["rng_state"]
    assert left == right


@pytest.mark.parametrize("strategy", ["sequential", "shuffle", "random"])
@pytest.mark.parametrize("capacity", [1, 8])
@pytest.mark.parametrize("rank", [0, 1])
def test_matches_sync_and_resume_without_skipping_queued_batches(
    strategy, capacity, rank
):
    sync, consumed = dataset(strategy, rank, 2), dataset(strategy, rank, 2)
    rng = torch.get_rng_state().clone()
    prefetch = BatchPrefetcher(consumed, 3, capacity)
    try:
        # Many batches cross epoch boundaries, including distributed slices.
        for _ in range(17):
            a, b = sync.get_batch_on_cpu(3), prefetch.get_batch_on_cpu(3)
            assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
            same_state(sync.state_dict(), consumed.state_dict())
        saved = consumed.state_dict()
    finally:
        prefetch.close()
    assert not prefetch._thread.is_alive()
    assert prefetch._queue.empty()
    assert torch.equal(torch.get_rng_state(), rng)
    restored = dataset(strategy, rank, 2)
    restored.load_state_dict(saved)
    resumed = BatchPrefetcher(restored, 3, capacity)
    try:
        for _ in range(5):
            a, b = sync.get_batch_on_cpu(3), resumed.get_batch_on_cpu(3)
            assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    finally:
        resumed.close()


def test_full_queue_does_not_advance_consumed_sampler_and_close_unblocks():
    ds = dataset("shuffle")
    for capacity in (0, -1, True, 1.5):
        candidate = None
        try:
            with pytest.raises(ValueError):
                candidate = BatchPrefetcher(ds, 2, cast(Any, capacity))
        finally:
            if candidate is not None:
                candidate.close()
    state = ds.state_dict()
    produced = threading.Event()
    calls = []

    def read(n):
        # The copied producer owns this bound method after explicit rebinding below.
        result = EpochDataset.get_batch_on_cpu(prefetch._producer, n)
        calls.append(1)
        if len(calls) >= 3:
            produced.set()
        return result

    # Use an event gate so construction and rebinding finish before production.
    gate = threading.Event()

    def gated(batch_size):
        gate.wait(5)
        return read(batch_size)

    ds.get_batch_on_cpu = gated
    prefetch = BatchPrefetcher(ds, 2, 2)
    try:
        gate.set()
        assert produced.wait(5)
        assert prefetch._queue.qsize() == 2
        same_state(ds.state_dict(), state)
    finally:
        gate.set()
        prefetch.close()
    assert prefetch._thread.daemon
    assert len(calls) == 3  # capacity plus at most one in-flight producer batch
    assert not prefetch._thread.is_alive()


def test_worker_error_reaches_training_and_stops_thread():
    ds = dataset("sequential")
    ds.get_batch_on_cpu = Mock(side_effect=OSError("disk failed"))
    prefetch = BatchPrefetcher(ds, 2, 2)
    with pytest.raises(RuntimeError, match="CPU batch prefetch failed") as error:
        prefetch.get_batch_on_cpu(2)
    assert isinstance(error.value.__cause__, OSError)
    assert not prefetch._thread.is_alive()


def test_loop_closes_worker_when_training_fails(monkeypatch):
    from types import SimpleNamespace

    from decoderlab.training import loop

    ds = dataset("sequential")
    context = SimpleNamespace(
        train_ds=ds,
        tokens_seen=0,
        train_config=SimpleNamespace(prefetch_batches=2, batch_size=2),
    )

    def fail(*args):
        assert isinstance(context.batch_prefetch, BatchPrefetcher)
        raise RuntimeError("training failed")

    monkeypatch.setattr(loop, "_run_training", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        loop.run_training(cast(Any, context), 100, cast(Any, None))
    assert context.batch_prefetch is None
    assert not any(t.name == "decoderlab-batch-prefetch" for t in threading.enumerate())
    context.tokens_seen = 100
    called = Mock(side_effect=AssertionError("Completed run started a producer"))
    monkeypatch.setattr("decoderlab.data.prefetch.BatchPrefetcher", called)
    monkeypatch.setattr(loop, "_run_training", lambda *args: {})
    assert loop.run_training(cast(Any, context), 100, cast(Any, None)) == {}
    called.assert_not_called()
