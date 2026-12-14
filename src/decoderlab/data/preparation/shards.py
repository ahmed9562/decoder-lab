"""Utilities for writing tokenized documents to binary shards."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class TokenShardWriter:
    """Write complete tokenized documents to .bin shards."""

    def __init__(
        self,
        output_dir: str | Path,
        target_tokens_per_shard: int,
        prefix: str,
        dtype: str = "uint16",
    ):
        self.output_dir = Path(output_dir)
        self.target_tokens_per_shard = target_tokens_per_shard
        self.dtype = np.dtype(dtype)
        if self.dtype.kind != "u":
            raise ValueError("TokenShardWriter requires an unsigned integer dtype.")
        self._max_token_id = np.iinfo(self.dtype).max
        self.prefix = prefix

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._buffer: list[np.ndarray] = []
        self._num_tokens = 0
        self._shard_id = 0
        self._num_documents = 0
        self._total_tokens = 0

    def add_document(
        self,
        token_ids: list[int] | np.ndarray,
    ) -> None:
        """Add one complete document to the current shard."""

        tokens = np.asarray(
            token_ids,
        )

        if tokens.size == 0:
            return

        if not np.issubdtype(
            tokens.dtype,
            np.integer,
        ):
            raise TypeError("token_ids must contain integers.")

        if np.any(tokens < 0):
            raise ValueError("Token IDs cannot be negative.")

        if np.any(tokens > self._max_token_id):
            raise ValueError(
                f"Token ID exceeds the maximum value "
                f"for dtype {self.dtype.name}: "
                f"{self._max_token_id}"
            )

        tokens = tokens.astype(
            self.dtype,
            copy=False,
        )

        if (
            self._num_tokens > 0
            and self._num_tokens + tokens.size > self.target_tokens_per_shard
        ):
            self.flush()

        self._buffer.append(tokens)
        self._num_tokens += tokens.size
        self._num_documents += 1
        self._total_tokens += tokens.size

    def flush(self) -> None:
        """Write the current shard to disk."""

        if not self._buffer:
            return

        tokens = np.concatenate(self._buffer)

        path = self.output_dir / (f"{self.prefix}_{self._shard_id:05d}.bin")

        tokens.tofile(path)

        self._buffer.clear()
        self._num_tokens = 0
        self._shard_id += 1

    def close(self) -> None:
        """Flush the final partially filled shard."""

        self.flush()

    @property
    def num_shards(self) -> int:
        """Return the number of shards written so far."""
        return self._shard_id

    @property
    def num_documents(self) -> int:
        """Return the number of documents written."""
        return self._num_documents

    @property
    def num_tokens(self) -> int:
        """Return the total number of tokens written."""
        return self._total_tokens
