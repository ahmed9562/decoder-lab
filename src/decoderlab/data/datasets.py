"""Dataset utilities for autoregressive language modeling."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch


class TextDataset:
    """Randomly sample fixed-length sequences from token shards."""

    identity: dict[str, Any] | None = None

    def __init__(
        self,
        shards: list[np.ndarray],
        block_size: int,
        *,
        rank: int = 0,
        world_size: int = 1,
    ):
        """Create a dataset from mapped or RAM-resident token shards."""

        if not shards:
            raise ValueError("TextDataset requires at least one token shard.")

        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")

        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid dataset rank/world_size")

        self.shards = shards
        self.block_size = block_size
        self.batch_generator: torch.Generator | None = None
        # Used by independent evaluation views; random sampling itself stays local.
        self.rank = rank
        self.world_size = world_size

        self.valid_starts = np.asarray(
            [max(0, len(shard) - block_size) for shard in shards],
            dtype=np.int64,
        )

        self.total_valid_starts = int(self.valid_starts.sum())

        if self.total_valid_starts <= 0:
            raise ValueError(
                "The provided shards do not contain enough "
                f"tokens for block_size={block_size}."
            )

        self._cumulative_starts = np.cumsum(self.valid_starts)

    def __len__(self) -> int:
        """Return the total number of valid starting positions."""

        return self.total_valid_starts

    def _sample_position(
        self,
        global_position: int,
    ) -> tuple[np.ndarray, int]:
        """Map a global position to a shard/local position."""

        shard_index = int(
            np.searchsorted(
                self._cumulative_starts,
                global_position,
                side="right",
            )
        )

        previous = 0 if shard_index == 0 else self._cumulative_starts[shard_index - 1]

        local_position = global_position - previous

        return (
            self.shards[shard_index],
            int(local_position),
        )

    def get_batch(
        self,
        batch_size: int,
        device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a batch from the configured token storage."""

        x, y = self.get_batch_on_cpu(batch_size)

        return x.to(device), y.to(device)

    def get_batch_on_cpu(
        self,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample and assemble a batch as CPU tensors."""

        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        if self.batch_generator is None:
            starts = torch.randint(self.total_valid_starts, (batch_size,)).tolist()
        else:
            # All ranks advance the same dedicated RNG, selecting disjoint slots.
            starts = torch.randint(
                self.total_valid_starts,
                (batch_size * self.world_size,),
                generator=self.batch_generator,
            ).tolist()
            starts = starts[self.rank * batch_size : (self.rank + 1) * batch_size]

        x = np.empty(
            (batch_size, self.block_size),
            dtype=np.int64,
        )

        y = np.empty(
            (batch_size, self.block_size),
            dtype=np.int64,
        )

        for batch_index, global_start in enumerate(starts):
            shard, local_start = self._sample_position(global_start)

            x[batch_index] = shard[local_start : local_start + self.block_size]

            y[batch_index] = shard[local_start + 1 : local_start + 1 + self.block_size]

        x = torch.from_numpy(x)
        y = torch.from_numpy(y)

        return x, y

    def state_dict(self):
        if self.batch_generator is None:
            return None
        return {
            "kind": "random",
            "version": 1,
            "shard_lengths": [len(shard) for shard in self.shards],
            "block_size": self.block_size,
            "world_size": self.world_size,
            "rng_state": self.batch_generator.get_state(),
        }

    def load_state_dict(self, state):
        expected = {
            "kind": "random",
            "version": 1,
            "shard_lengths": [len(shard) for shard in self.shards],
            "block_size": self.block_size,
            "world_size": self.world_size,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"Sampler checkpoint mismatch for {key}")
        self.batch_generator = torch.Generator()
        self.batch_generator.set_state(state["rng_state"].cpu())


def train_val_split(
    data,
    val_fraction: float,
):
    """Split a token corpus into two views without copying it."""

    n = int((1 - val_fraction) * len(data))

    return data[:n], data[n:]


def load_token_memmap(
    path: str | Path,
) -> np.memmap:
    """Open a tokenized corpus and validate its stored metadata."""

    path = Path(path)
    metadata_path = path.with_suffix(".json")

    if not path.is_file():
        raise FileNotFoundError(f"Token corpus not found: {path}")

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Token corpus metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if "dtype" not in metadata:
        raise ValueError(f"Token corpus metadata is missing 'dtype': {metadata_path}")

    if "num_tokens" not in metadata:
        raise ValueError(
            f"Token corpus metadata is missing 'num_tokens': {metadata_path}"
        )

    dtype_name = metadata["dtype"]

    try:
        dtype = np.dtype(dtype_name)
    except TypeError as exc:
        raise ValueError(f"Invalid token corpus dtype: {dtype_name!r}") from exc

    num_tokens = metadata["num_tokens"]

    if not isinstance(num_tokens, int):
        raise ValueError(  # noqa: TRY004
            f"Invalid num_tokens in metadata: {num_tokens!r}"
        )

    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")

    expected_bytes = num_tokens * dtype.itemsize

    actual_bytes = path.stat().st_size

    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Token corpus size mismatch for {path}: "
            f"metadata declares {num_tokens:,} tokens "
            f"({expected_bytes:,} bytes), "
            f"but file contains {actual_bytes:,} bytes."
        )

    return np.memmap(
        path,
        dtype=dtype,
        mode="r",
        shape=(num_tokens,),
    )


def load_token_shards(
    path: str | Path,
    dtype: str | None = None,
    expected_vocab_size: int | None = None,
    *,
    preload: bool = False,
    preload_workers: int = 4,
    expected_tokenizer_sha256: str | None = None,
    identity_out: dict | None = None,
) -> list[np.ndarray]:
    """Validate shards and open memory maps, or read compact token arrays into RAM."""
    if not isinstance(preload, bool):
        raise TypeError("preload must be a boolean")

    if type(preload_workers) is not int or preload_workers < 1:
        raise ValueError("preload_workers must be a positive integer")

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Token shard directory not found: {path}")

    if not path.is_dir():
        raise NotADirectoryError(f"Expected token shard directory: {path}")

    manifest_path = path / "manifest.json"
    manifest = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid token shard manifest: {manifest_path}")

    manifest_dtype = manifest.get("dtype") if manifest is not None else None
    if (
        dtype is not None
        and manifest_dtype is not None
        and np.dtype(dtype) != np.dtype(manifest_dtype)
    ):
        raise ValueError(
            f"Requested dtype {dtype!r} does not match manifest "
            f"dtype {manifest_dtype!r} in {manifest_path}."
        )

    token_dtype = np.dtype(dtype or manifest_dtype or "uint16")

    if token_dtype not in (
        np.dtype("uint16"),
        np.dtype("uint32"),
    ):
        raise ValueError(
            f"Unsupported token dtype: {token_dtype}. Expected uint16 or uint32."
        )

    paths = sorted(path.glob("*.bin"))

    if not paths:
        raise FileNotFoundError(f"No token shards found in: {path}")

    if manifest is not None:
        if expected_vocab_size is not None:
            manifest_vocab_size = manifest.get("vocab_size")
            if manifest_vocab_size != expected_vocab_size:
                raise ValueError(
                    f"Tokenizer vocabulary mismatch for {path}: "
                    f"manifest has {manifest_vocab_size!r}, "
                    f"tokenizer has {expected_vocab_size:,}."
                )
        declared_shards = manifest.get("num_shards")
        if declared_shards is not None and declared_shards != len(paths):
            raise ValueError(
                f"Shard count mismatch for {path}: manifest declares "
                f"{declared_shards}, found {len(paths)} .bin files. "
                "Use a fresh output directory when preparing data."
            )

    # Validate every file before allocating RAM or dispatching concurrent reads.
    entries = []
    for shard_path in paths:
        file_size = shard_path.stat().st_size
        if file_size == 0:
            continue
        if file_size % token_dtype.itemsize:
            raise ValueError(
                f"Shard size is not aligned with dtype {token_dtype}: {shard_path}"
            )
        entries.append((shard_path, file_size // token_dtype.itemsize))
    if not entries:
        raise ValueError(f"All token shards are empty: {path}")
    if manifest is not None:
        declared_tokens = manifest.get("num_tokens")
        actual_tokens = sum(count for _, count in entries)
        if declared_tokens is not None and declared_tokens != actual_tokens:
            raise ValueError(
                f"Token count mismatch for {path}: manifest declares "
                f"{declared_tokens}, found {actual_tokens}."
            )

    import warnings

    from decoderlab.checkpoints.io import sha256_file

    if expected_tokenizer_sha256 is not None:
        declared = manifest.get("tokenizer_sha256") if manifest else None
        if declared is None:
            warnings.warn(
                "Legacy dataset lacks tokenizer identity; vocabulary size alone cannot verify token mapping",
                RuntimeWarning,
                stacklevel=2,
            )
        elif declared != expected_tokenizer_sha256:
            raise ValueError("Prepared dataset tokenizer identity mismatch")
    declared_files = manifest.get("shards") if manifest else None
    if declared_files is not None and [item["name"] for item in declared_files] != [
        p.name for p in paths
    ]:
        raise ValueError("Dataset shard identity/name mismatch")
    if identity_out is not None or declared_files is not None:
        actual = [
            {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in paths
        ]
        if declared_files is not None and declared_files != actual:
            raise ValueError("Dataset shard content identity mismatch")
        if identity_out is not None:
            identity_out.update(dtype=token_dtype.name, shards=actual)

    def read_shard(entry):
        shard_path, num_tokens = entry
        if not preload:
            return np.memmap(
                shard_path, dtype=token_dtype, mode="r", shape=(num_tokens,)
            )
        try:
            shard = np.fromfile(shard_path, dtype=token_dtype, count=num_tokens)
        except MemoryError as exc:
            raise MemoryError(
                "Insufficient RAM to preload token shards; set data.preload: false"
            ) from exc
        if len(shard) != num_tokens:
            raise ValueError(f"Token shard changed while loading: {shard_path}")
        shard.flags.writeable = False
        return shard

    workers = min(preload_workers, len(entries)) if preload else 1
    if workers == 1:
        shards = [read_shard(entry) for entry in entries]
    else:
        # Threads share arrays without serialization; map preserves sorted shard order.
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="token-preload"
        ) as pool:
            shards = list(pool.map(read_shard, entries))

    return shards
