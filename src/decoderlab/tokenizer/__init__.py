import json
from pathlib import Path
from typing import cast

from .base import Tokenizer
from .char import CharTokenizer
from .fast_bpe import FastBPETokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a tokenizer from a self-describing JSON file."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    tokenizer_type = payload["type"]

    if tokenizer_type == "char":
        return cast(Tokenizer, CharTokenizer.load(str(path)))

    if tokenizer_type == "bpe":
        return cast(Tokenizer, FastBPETokenizer.load(str(path)))

    raise ValueError(f"Unknown tokenizer type: {tokenizer_type!r}")


__all__ = [
    "CharTokenizer",
    "FastBPETokenizer",
    "Tokenizer",
    "load_tokenizer",
]
