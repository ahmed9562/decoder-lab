"Standalone tokenizer training entry point."

from __future__ import annotations

from pathlib import Path

from decoderlab.data.preparation.fineweb import iter_fineweb_text
from decoderlab.data.preparation.local import iter_local_text
from decoderlab.tokenizer.fast_bpe import FastBPETokenizer


def train_tokenizer(
    output_path: str | Path,
    vocab_size: int,
    config: str,
    max_documents: int | None,
    max_tokens: int | None,
    input_path: str | Path | None = None,
    min_frequency: int = 1,
    revision: str | None = None,
) -> None:
    """Train a BPE tokenizer from a text corpus and save it."""

    if type(min_frequency) is not int or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")
    if input_path is not None and revision is not None:
        raise ValueError("source.revision applies only to fineweb")
    output_path = Path(output_path)

    print(f"Config: {config}")
    print(f"Vocabulary size: {vocab_size}")

    if max_documents is not None:
        print(f"Maximum documents: {max_documents}")
    elif max_tokens is not None:
        print(f"Maximum FineWeb-reported tokens: {max_tokens:,}")
    else:
        print("Maximum documents: all")

    print()

    if input_path is not None and max_tokens is not None:
        raise ValueError(
            "Local input supports --max-documents, not source --max-tokens"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    texts = (
        iter_local_text(input_path, max_documents)
        if input_path is not None
        else iter_fineweb_text(
            config=config,
            split="train",
            max_documents=max_documents,
            max_tokens=max_tokens,
            **({"revision": revision} if revision is not None else {}),
        )
    )

    try:
        tokenizer = FastBPETokenizer.from_iterator(
            texts,
            vocab_size=vocab_size,
            **({"min_frequency": min_frequency} if min_frequency != 1 else {}),
        )
    finally:
        close = getattr(texts, "close", None)
        if close is not None:
            close()

    tokenizer.save(output_path)

    print()
    print(f"Tokenizer saved to: {output_path}")
    print(f"Vocabulary: {tokenizer.vocab_size}")
