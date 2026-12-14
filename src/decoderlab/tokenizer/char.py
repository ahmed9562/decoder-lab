"""Character-level tokenizer with JSON serialization."""

from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, chars: list[str]):
        """Map individual characters to integer token IDs and back."""
        self.chars = chars
        self.stoi = {char: i for i, char in enumerate(chars)}
        self.itos = dict(enumerate(chars))

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens in the vocabulary."""
        return len(self.chars)

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build a tokenizer from the unique characters in a text corpus."""
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        """Encode a string as a sequence of token IDs."""
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a string."""
        return "".join([self.itos[i] for i in ids])

    def save(self, path: str | Path) -> None:
        """Save the vocabulary to a JSON file."""
        payload = {
            "type": "char",
            "chars": self.chars,
        }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str) -> CharTokenizer:
        """Load a tokenizer from a JSON file."""
        payload = json.loads(Path(path).read_text())
        if payload["type"] != "char":
            raise ValueError(f"Expected a char tokenizer, got {payload['type']!r}")
        return cls(payload["chars"])
