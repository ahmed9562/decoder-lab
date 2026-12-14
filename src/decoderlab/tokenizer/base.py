from __future__ import annotations

from pathlib import Path
from typing import Protocol


class Tokenizer(Protocol):
    """Common interface implemented by all tokenizers."""

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens in the vocabulary."""
        ...

    def encode(self, text: str) -> list[int]:
        """Encode text into a sequence of token IDs."""
        ...

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into text."""
        ...

    def save(self, path: str | Path) -> None:
        """Save the tokenizer to disk."""
        ...
