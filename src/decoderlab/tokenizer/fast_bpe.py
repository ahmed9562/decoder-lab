"""Fast BPE tokenizer backed by Hugging Face Tokenizers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = {
    "unk": "<unk>",
    "eos": "<|endoftext|>",
    "pad": "<|pad|>",
    "im_start": "<|im_start|>",
    "im_sep": "<|im_sep|>",
    "im_end": "<|im_end|>",
    "fim_suffix": "<|fim_suffix|>",
}


class FastBPETokenizer:
    """Fast BPE tokenizer using the Rust-backed `tokenizers` library.

    This class adapts Hugging Face's tokenizer implementation to the
    interface used by DecoderLab.
    """

    def __init__(self, tokenizer: HFTokenizer):
        self._tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens in the vocabulary."""
        return self._tokenizer.get_vocab_size()

    def _special_token_id(self, name: str) -> int:
        token = SPECIAL_TOKENS[name]
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Tokenizer does not contain special token {token!r}.")
        return token_id

    @property
    def eos_token_id(self) -> int:
        """ID used to mark the end of a pretraining document."""
        return self._special_token_id("eos")

    @property
    def pad_token_id(self) -> int:
        """ID reserved for padding; mask it from attention/loss when used."""
        return self._special_token_id("pad")

    @property
    def im_start_token_id(self) -> int:
        return self._special_token_id("im_start")

    @property
    def im_sep_token_id(self) -> int:
        return self._special_token_id("im_sep")

    @property
    def im_end_token_id(self) -> int:
        return self._special_token_id("im_end")

    @property
    def fim_suffix_token_id(self) -> int:
        return self._special_token_id("fim_suffix")

    @property
    def special_token_ids(self) -> dict[str, int]:
        """Return IDs for the reserved tokenizer special tokens."""
        return {name: self._special_token_id(name) for name in SPECIAL_TOKENS}

    @staticmethod
    def _trainer(vocab_size: int, min_frequency: int = 1) -> BpeTrainer:
        if type(min_frequency) is not int or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")
        if vocab_size < len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be at least {len(SPECIAL_TOKENS)} "
                "to fit the reserved special tokens."
            )
        return BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS.values()),
            show_progress=True,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        vocab_size: int,
        *,
        min_frequency: int = 1,
    ) -> FastBPETokenizer:
        """Train a BPE tokenizer directly from a text file."""

        tokenizer = HFTokenizer(BPE(unk_token="<unk>"))

        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()

        trainer = cls._trainer(vocab_size, min_frequency)

        tokenizer.train(
            [str(path)],
            trainer,
        )

        return cls(tokenizer)

    @classmethod
    def from_iterator(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        *,
        min_frequency: int = 1,
    ):
        tokenizer = HFTokenizer(BPE(unk_token="<unk>"))

        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()

        trainer = cls._trainer(vocab_size, min_frequency)

        tokenizer.train_from_iterator(
            texts,
            trainer,
        )

        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> FastBPETokenizer:
        """Load a tokenizer saved in the project format."""

        path = Path(path)

        payload = json.loads(path.read_text(encoding="utf-8"))

        if payload["type"] != "bpe":
            raise ValueError(f"Expected a BPE tokenizer, got {payload['type']!r}")

        tokenizer = HFTokenizer.from_str(json.dumps(payload["tokenizer"]))

        return cls(tokenizer)

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs."""
        encoding = self._tokenizer.encode(text)
        return encoding.ids

    def encode_batch(
        self,
        texts: list[str],
    ) -> list[list[int]]:
        """Encode multiple documents using the Rust-backed tokenizer."""
        if not texts:
            return []

        encodings = self._tokenizer.encode_batch(texts)
        return [encoding.ids for encoding in encodings]

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into text."""
        return self._tokenizer.decode(ids)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save the tokenizer using the project's tokenizer format."""

        path = Path(path)

        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "format_version": 1,
            "type": "bpe",
            "backend": "huggingface",
            "vocab_size": self.vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "tokenizer": json.loads(self._tokenizer.to_str()),
        }

        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
