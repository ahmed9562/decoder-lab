"""Bounded CPU batch preparation with consumed-only sampler progress."""

from __future__ import annotations

import copy
import queue
import threading

import torch

from decoderlab.data.sampling import EpochDataset


class BatchPrefetcher:
    """One producer owns its sampler; training owns the consumed sampler view.

    Shards and immutable epoch permutations are shared, never copied wholesale.
    No worker operation accesses CUDA or the global training RNG.
    """

    def __init__(self, dataset, batch_size: int, capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("prefetch capacity must be a positive integer")
        self.dataset = dataset
        self.batch_size = batch_size
        self._queue = queue.Queue(maxsize=capacity)
        self._stop = threading.Event()
        self._producer = copy.copy(dataset)
        if not isinstance(dataset, EpochDataset):
            if dataset.batch_generator is None:
                raise ValueError(
                    "Random prefetch requires a dedicated sampling generator"
                )
            self._producer.batch_generator = torch.Generator()
            self._producer.batch_generator.set_state(
                dataset.batch_generator.get_state()
            )
        self._thread = threading.Thread(
            target=self._run, name="decoderlab-batch-prefetch", daemon=True
        )
        self._thread.start()

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return
            except queue.Full:
                pass

    def _run(self):
        try:
            while not self._stop.is_set():
                batch = self._producer.get_batch_on_cpu(self.batch_size)
                if isinstance(self._producer, EpochDataset):
                    state = (
                        self._producer.epoch,
                        self._producer.position,
                        self._producer._order,
                    )
                else:
                    state = self._producer.batch_generator.get_state()
                self._put((batch, state, None))
        except Exception as exc:  # noqa: BLE001 - Transport arbitrary producer errors to the consuming thread.
            self._put((None, None, exc))

    def get_batch_on_cpu(self, batch_size):
        if batch_size != self.batch_size:
            raise ValueError("Prefetch batch size cannot change during a run")
        if self._stop.is_set():
            raise RuntimeError("Batch prefetcher is closed")
        batch, state, error = self._queue.get()
        if error is not None:
            self.close()
            raise RuntimeError("CPU batch prefetch failed") from error
        if isinstance(self.dataset, EpochDataset):
            self.dataset.epoch, self.dataset.position, self.dataset._order = state
        else:
            self.dataset.batch_generator.set_state(state)
        return batch

    def close(self):
        self._stop.set()
        self._thread.join()
        # Release unread tensors and permutation references immediately.
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
