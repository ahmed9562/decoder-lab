"""Epoch coverage over a logical token stream spanning memory-mapped shards."""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
import torch

from decoderlab.data.datasets import TextDataset


class EpochCoverage(TypedDict):
    completed_epochs: int
    sequence_position: int
    sequences_per_epoch: int
    epoch_fraction: float


class EpochDataset(TextDataset):
    """Visit each fixed-length sequence once per epoch, optionally shuffled.

    The final sequence is aligned to the stream end, overlapping its predecessor
    when necessary. Full batches wrap into the next epoch rather than dropping
    sequences. Every rank advances the same global cursor, then selects its slice.
    """

    def __init__(
        self, shards, block_size, *, shuffle=True, seed=1337, rank=0, world_size=1
    ):
        if block_size < 1 or not shards:
            raise ValueError("Epoch sampling requires shards and a positive block size")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid sampler rank/world_size")
        self.shards = shards
        self.block_size = block_size
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.lengths = [len(shard) for shard in shards]
        self.ends = np.cumsum(self.lengths, dtype=np.int64)
        self.total_tokens = int(self.ends[-1])
        if self.total_tokens <= block_size:
            raise ValueError("Epoch sampling needs more tokens than block_size")
        self.num_sequences = math.ceil((self.total_tokens - 1) / block_size)
        self.epoch = 0
        self.position = 0
        self._order = None
        self._make_order()

    def __len__(self):
        return self.num_sequences

    def _make_order(self):
        self._order = None
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            self._order = torch.randperm(self.num_sequences, generator=generator)

    def _next_indices(self, batch_size):
        indices = []
        for slot in range(batch_size * self.world_size):
            index = (
                int(self._order[self.position])
                if self._order is not None
                else self.position
            )
            if slot // batch_size == self.rank:
                indices.append(index)
            self.position += 1
            if self.position == self.num_sequences:
                self.epoch += 1
                self.position = 0
                self._make_order()
        return indices

    def _read(self, start, length):
        parts = []
        while length:
            shard_index = int(np.searchsorted(self.ends, start, side="right"))
            previous_end = int(self.ends[shard_index - 1]) if shard_index else 0
            offset = start - previous_end
            count = min(length, self.lengths[shard_index] - offset)
            parts.append(
                np.asarray(
                    self.shards[shard_index][offset : offset + count], dtype=np.int64
                )
            )
            start += count
            length -= count
        return np.concatenate(parts)

    def get_batch_on_cpu(self, batch_size):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        sequences = []
        for index in self._next_indices(batch_size):
            start = min(
                index * self.block_size, self.total_tokens - self.block_size - 1
            )
            sequences.append(self._read(start, self.block_size + 1))
        tokens = np.stack(sequences)
        return (
            torch.from_numpy(tokens[:, :-1].copy()),
            torch.from_numpy(tokens[:, 1:].copy()),
        )

    def state_dict(self):
        # rank is intentionally omitted: all ranks share a global cursor.
        return {
            "version": 1,
            "epoch": self.epoch,
            "position": self.position,
            "shard_lengths": self.lengths,
            "block_size": self.block_size,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state):
        expected = self.state_dict()
        for key in (
            "version",
            "shard_lengths",
            "block_size",
            "shuffle",
            "seed",
            "world_size",
        ):
            if state.get(key) != expected[key]:
                raise ValueError(f"Sampler checkpoint mismatch for {key}")
        epoch, position = state["epoch"], state["position"]
        if epoch < 0 or not 0 <= position < self.num_sequences:
            raise ValueError("Invalid sampler checkpoint position")
        self.epoch, self.position = epoch, position
        self._make_order()

    def coverage(self) -> EpochCoverage:
        return {
            "completed_epochs": self.epoch,
            "sequence_position": self.position,
            "sequences_per_epoch": self.num_sequences,
            "epoch_fraction": self.position / self.num_sequences,
        }
